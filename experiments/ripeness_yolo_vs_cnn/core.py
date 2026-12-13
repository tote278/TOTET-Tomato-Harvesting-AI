"""Offline primitives. Class labels never influence box matching."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SOURCE_CLASSES = ('l_fully_ripened', 'l_half_ripened', 'l_green')
CLASSES = ('fully_ripe', 'partially_ripe', 'green')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def mapping(categories):
    if len(categories) != 3 or {c['name'] for c in categories} != set(SOURCE_CLASSES):
        raise ValueError('Expected exactly the three Laboro little-tomato classes')
    result = {c['id']: SOURCE_CLASSES.index(c['name']) for c in categories}
    if len(result) != 3:
        raise ValueError('Duplicate category ID')
    return result


def rgb(path, expected=None):
    with Image.open(path) as im:
        result = ImageOps.exif_transpose(im).convert('RGB')
    if expected is not None and result.size != tuple(expected):
        raise ValueError(f'Oriented dimensions {result.size} != {expected}')
    return result


def pixel_sha(im):
    return hashlib.sha256(f'{im.width}x{im.height}:RGB:'.encode() + im.tobytes()).hexdigest()


def crop_bounds(box, width, height):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError('Invalid xyxy')
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Empty/inverted box')
    result = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(width, math.ceil(x2)), min(height, math.ceil(y2)))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError('Box outside image')
    return result


def crop(im, box, size=96):
    cut = im.crop(crop_bounds(box, *im.size))
    scaled = ImageOps.contain(cut, (size, size), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(scaled, ((size-scaled.width)//2, (size-scaled.height)//2))
    return np.asarray(canvas).copy()


def phash(im):
    gray = np.asarray(im.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    basis = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32)[None, :] + .5))
    coeff = (basis @ gray @ basis.T).ravel()[1:]
    return sum(int(v) << i for i, v in enumerate(coeff > np.median(coeff)))


def check_leakage(images):
    seen = {field: {} for field in ('source_key', 'source_sha256', 'pixels_sha256')}
    groups = {}
    for im in images:
        for field, values in seen.items():
            previous = values.setdefault(im[field], im['split'])
            if previous != im['split']:
                raise ValueError(f'Cross-split leakage: {field} {im[field]}')
        if im['split'] != 'test':
            previous = groups.setdefault(im['group'], im['split'])
            if previous != im['split']:
                raise ValueError('Train/val group leakage')


def match_boxes(pred, gt, threshold=.5):
    edges = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            inter = max(0., min(p[2], g[2])-max(p[0], g[0])) * max(0., min(p[3], g[3])-max(p[1], g[1]))
            union = (p[2]-p[0])*(p[3]-p[1]) + (g[2]-g[0])*(g[3]-g[1]) - inter
            iou = inter/union if union > 0 else 0.
            if iou >= threshold:
                edges.append((-iou, i, j))
    used_p, used_g, pairs = set(), set(), []
    for negative_iou, i, j in sorted(edges):
        if i not in used_p and j not in used_g:
            pairs.append((i, j, -negative_iou))
            used_p.add(i)
            used_g.add(j)
    return pairs


def assert_same_boxes(a, b):
    if len(a) != len(b):
        raise ValueError('A/B detection count differs')
    for x, y in zip(a, b):
        if x['detection_id'] != y['detection_id'] or x['xyxy'] != y['xyxy']:
            raise ValueError('A/B box identity/coordinates differ')


def metrics(truth, prediction):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(truth, prediction, strict=True):
        cm[t, p] += 1
    f1 = [2*cm[i, i]/max(1, cm[i].sum()+cm[:, i].sum()) for i in range(3)]
    nonripe = int(cm[1:].sum())
    false_ripe = int(cm[1:, 0].sum())
    return {'n': int(cm.sum()), 'confusion_matrix_rows_gt_columns_prediction': cm.tolist(),
            'macro_f1': float(np.mean(f1)), 'f1_per_class': f1,
            'false_ripe_count': false_ripe, 'nonripe_denominator': nonripe,
            'false_ripe_rate': false_ripe/nonripe if nonripe else None,
            'ripe_recall': int(cm[0, 0])/int(cm[0].sum()) if cm[0].sum() else None,
            'ripe_denominator': int(cm[0].sum())}
