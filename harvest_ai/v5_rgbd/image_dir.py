"""RGB-only research source. Every selection is local to an individual image."""

import csv
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import FLAGS
from .engine import CLASSES, Detector
from .harvest import RIPE, propose_rgb_branches, research_roi
from .samples import publish

LABELS = ('RESEARCH_ONLY', 'RGB_ONLY', 'NO_DEPTH_VALIDATION')
EXTENSIONS = {'.jpg', '.jpeg', '.png'}
STILL_ROI_PIXELS = 3_000_000
COLORS = dict(zip(CLASSES.values(), ('#ff5d5d', '#f3bf62', '#63d48b')))
STRUCTURES = {'tomato': '#ffba72', 'main_stem': '#71caff', 'peduncle': '#7fe3d5', 'petiole': '#b4c7ff'}
CSV_FIELDS = ('image_id', 'name', *CLASSES.values(), 'selected_prediction_id', 'candidates', 'structure_boxes',
              'status', 'reason_codes', 'source_sha256', 'labels')


class ImageReadError(ValueError):
    pass


class ImageDirectory:
    def __init__(self, root, detector, structures=None, *, models=None):
        self.root = Path(root).resolve(strict=True)
        files = sorted((p for p in self.root.iterdir()
                        if p.suffix.lower() in EXTENSIONS and p.is_file() and p.resolve().parent == self.root),
                       key=lambda path: (path.name.casefold(), path.name))
        if not files:
            raise ValueError('No JPG, JPEG or PNG images in the input folder')
        self.files = {f'image-{i:05}': path for i, path in enumerate(files, 1)}
        self.detector, self.structures, self.models = detector, structures, models
        self.lock = RLock()
        self._cached_image = lru_cache(maxsize=3)(self._analyze)

    @property
    def harvest(self):
        return self.structures is not None

    def catalog(self):
        return [dict(image_id=key, name=path.name) for key, path in self.files.items()]

    def image(self, image_id):
        with self.lock:
            rgb, result, _ = self._cached_image(image_id)
            return rgb, result

    def original(self, image_id):
        with self.lock:
            _, result, source = self._cached_image(image_id)
            return source, result['source_mime']

    def _analyze(self, image_id):
        path = self.files[image_id]
        if path.resolve().parent != self.root:
            raise ImageReadError(f'Image outside input folder: {path.name}')
        try:
            source_bytes = path.read_bytes()
            with Image.open(BytesIO(source_bytes)) as image:
                if image.format not in {'PNG', 'JPEG'}:
                    raise ValueError('Expected JPEG or PNG')
                mime = {'PNG': 'image/png', 'JPEG': 'image/jpeg'}[image.format]
                rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ImageReadError(f'Cannot read {path.name}') from exc
        height, width = rgb.shape[:2]
        predictions = self.detector.predict_rgb(rgb, image_id)
        structures, pose = [], []
        if self.harvest:
            ripe_rois = [research_roi(p['bbox_xyxy'], width, height)
                         for p in predictions if p['class_name'] == RIPE]
            structures, pose = self.structures(Image.fromarray(rgb), ripe_rois)
        result = dict(schema='totet.v5.image_dir.predictions_v1', source='image_dir', image_id=image_id,
                      name=path.name, width=width, height=height, labels=list(LABELS), source_mime=mime,
                      source_sha256=sha256(source_bytes).hexdigest(), rgb_pixels_sha256=sha256(rgb.tobytes()).hexdigest(),
                      coordinate_space='EXIF_ORIENTED_NATIVE_PIXELS', detector=self.detector.info,
                      model_inventory=self.models, predictions=predictions, structure_boxes=structures,
                      structure_pose=pose, cut_xyz_m=None, **FLAGS)
        return rgb, result, source_bytes

    def review(self, image_id, selected=None):
        rgb, result = self.image(image_id)
        review = dict(schema='totet.v5.image_dir.review_v1', image_id=image_id, source='image_dir',
                      source_sha256=result['source_sha256'], labels=list(LABELS), selected_fruit=None,
                      status='UNSELECTED', branches=[], reason_codes=['NO_DEPTH_VALIDATION'], roi_xyxy=None,
                      association_status='UNVERIFIED', physical_identity_verified=False, cut_xyz_m=None, **FLAGS)
        if selected is None:
            return review
        if not self.harvest:
            raise ValueError('Enable harvest to select a ripe fruit')
        fruit = next((row for row in result['predictions']
                      if row['prediction_id'] == selected and row['class_name'] == RIPE), None)
        if fruit is None:
            raise ValueError('Select a ripe prediction from this image')
        neighbors = [row['bbox_xyxy'] for row in result['predictions'] if row is not fruit]
        proposal = propose_rgb_branches(rgb, fruit, neighbors, result['structure_boxes'], result['structure_pose'],
                                        max_roi_pixels=STILL_ROI_PIXELS)
        branches = [dict(branch, prediction_id=selected, scope='IMAGE_2D_ONLY') for branch in proposal['branches']]
        reasons = review['reason_codes'] + proposal['reason_codes']
        if len(branches) != 1 or branches[0]['status'] != 'PEDICEL_CANDIDATE':
            reasons.append('ASSOCIATION_UNKNOWN')
        if proposal['occlusion_proxy'] >= .25:
            reasons.append('FRUIT_OCCLUSION_PROXY')
        return dict(review, selected_fruit=fruit, status='NEEDS_REOBSERVATION', branches=branches,
                    reason_codes=reasons, roi_xyxy=proposal['roi_xyxy'])


def open_source(root, device, harvest):
    detector = Detector(device)
    if not harvest:
        return ImageDirectory(root, detector)
    from .harvest_models import HarvestVision

    vision = HarvestVision(detector.device)

    def structures(image, rois):
        boxes, pose, _ = vision.structure_predictions(image, rois, lambda _name, call, *args: call(*args))
        return boxes, pose

    return ImageDirectory(root, detector, structures, models=vision.inventory)


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def annotated_image(rgb, result, review):
    image = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(image)
    width = max(2, min(image.size)//400)
    size = max(11, min(image.size)//54)
    font = ImageFont.load_default(size=size)

    def mark(box, label, color, stroke):
        draw.rectangle(tuple(box), outline=color, width=stroke)
        l, t = int(box[0]), max(0, int(box[1])-size-5)
        bounds = draw.textbbox((l+2, t+1), label, font=font)
        draw.rectangle((l, t, bounds[2]+2, max(bounds[3]+2, t+size+3)), fill=color)
        draw.text((l+2, t+1), label, fill='#101417', font=font)

    for box in result['structure_boxes']:
        mark(box['bbox_xyxy_px'], 'WUR '+box['class_name'], STRUCTURES[box['class_name']], width)
    selected = review['selected_fruit']
    for item in result['predictions']:
        if item != selected:
            mark(item['bbox_xyxy'], f"{item['class_name']} {item['confidence']:.0%}", COLORS[item['class_name']], width)
    if selected:
        mark(selected['bbox_xyxy'], 'SELECTED FRUIT', '#78baff', width+1)
        for branch in review['branches']:
            draw.line(list(map(tuple, branch['centerline_uv'])), fill='#dfabff', width=width+1)
            u, v = branch['attachment_hint_uv']
            draw.text((u+4, max(0, v-size)), 'candidate pedicel' if branch['status']=='PEDICEL_CANDIDATE'
                      else 'unverified branch', fill='#f1caff', font=font, stroke_width=1, stroke_fill='#101417')
    footer = ' / '.join(LABELS)
    draw.text((3, max(0, image.height-size-4)), footer, font=font, fill='white',
              stroke_width=2, stroke_fill='#101417')
    return image


def overlay(rgb, result, review):
    return png_bytes(annotated_image(rgb, result, review))


def summary_row(result, review):
    counts = {name: 0 for name in CLASSES.values()}
    for item in result['predictions']:
        counts[item['class_name']] += 1
    return dict(image_id=result['image_id'], name=result['name'], **counts,
                selected_prediction_id=(review['selected_fruit'] or {}).get('prediction_id'),
                candidates=len(review['branches']), structure_boxes=len(result['structure_boxes']),
                status=review['status'], reason_codes='|'.join(review['reason_codes']),
                source_sha256=result['source_sha256'], labels='|'.join(LABELS))


def summary_csv(rows):
    buffer = StringIO(newline='')
    writer = csv.DictWriter(buffer, CSV_FIELDS)
    writer.writeheader()
    # Image names are user input and CSV files can be opened by spreadsheet apps.
    for row in rows:
        name = row['name']
        writer.writerow(dict(row, name="'"+name if name.lstrip().startswith(('=', '+', '-', '@')) else name))
    return buffer.getvalue().encode('utf-8-sig')


def review_artifacts(source, image_id, selected=None):
    with source.lock:
        rgb, result = source.image(image_id)
        review = source.review(image_id, selected)
    row = summary_row(result, review)
    files = {'overlay.png': overlay(rgb, result, review), 'summary.csv': summary_csv([row])}
    for name, payload in [('predictions.json', result), ('harvest_review.json', review)]:
        files[name] = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode('utf-8')
    return files, row


def export_results(source, output, *, selected=None):
    target = Path(output).absolute()
    if target.exists():
        raise FileExistsError(f'Export already exists: {target}')
    selected = selected or {}
    if set(selected)-source.files.keys():
        raise ValueError('Unknown image ID in selections')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.image-dir-', dir=target.parent) as directory:
        stage = Path(directory)/'export'
        stage.mkdir()
        rows = []
        for record in source.catalog():
            image_id = record['image_id']
            try:
                artifacts, row = review_artifacts(source, image_id, selected.get(image_id))
            except ImageReadError:
                rows.append(dict(record, status='IMAGE_ERROR', labels='|'.join(LABELS), reason_codes='IMAGE_DECODE_FAILED'))
                continue
            folder = stage/image_id
            folder.mkdir()
            for name, contents in artifacts.items():
                if name != 'summary.csv':
                    (folder/name).write_bytes(contents)
            rows.append(row)
        (stage/'summary.csv').write_bytes(summary_csv(rows))
        return publish(stage, target)
