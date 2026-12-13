"""Frame-bound V6.2 research on detached frames from the existing ZED worker."""

from collections import deque
from copy import deepcopy
from dataclasses import asdict
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from threading import RLock
from time import monotonic, perf_counter
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from . import FLAGS
from .engine import DIGEST, sha256 as file_sha256
from .geometry import aligned_points
from .harvest import RIPE, research_roi, thin
from .samples import RUNTIME, publish, safe_directory, write_json

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / 'experiments/fruit_guided_pedicel_v6'
sys.path.insert(0, str(V6))
try:
    from active_v62 import NATIVE, SAME, ReviewEpisode
    from adaptive_v63 import adaptive_search, trace_v63
    from checkpoints_v62 import CHECKPOINTS
    from fusion_v6 import Binding, ModelEvidence, Transform, fuse, touches
    from metrics_v6 import binary_mask
    from pipeline_v6 import INFERENCE
finally:
    sys.path.remove(str(V6))

ADAPTIVE_MODES = {'adaptive_roi': False, 'adaptive_full': True}
MODES = {key: (key,) for key in CHECKPOINTS} | {'compare_a': ('a_roi', 'a_full')} | dict.fromkeys(ADAPTIVE_MODES, ())
COLORS = {'fruit': (89, 93, 240), 'calyx': (212, 202, 104), 'pedicel': (112, 255, 59)}
SCENES = {'SCREEN_RGB_TEST', 'CALIBRATION_OBJECT', 'REAL_FRUIT_OPERATOR_DECLARED'}
PILOT = ROOT / 'harvest_ai/v2/templates/rgb_pilot_28.template.json'


def digest_rgb(rgb):
    return sha256(memoryview(np.ascontiguousarray(rgb))).hexdigest()


def components(mask):
    return cv2.connectedComponents(mask, connectivity=8)[0] - 1


def mask_evidence(masks, roi, bbox):
    """Describe candidate geometry before the unchanged trace gate."""
    fruit = {}
    for key, mask in masks['fruit'].items():
        x, y, w, h = cv2.boundingRect(mask)
        l, t, r, b = bbox
        overlap = max(0., min(r, x+w)-max(l, x)) * max(0., min(b, y+h)-max(t, y))
        if overlap and overlap / (w*h + (r-l)*(b-t) - overlap) >= .5:
            fruit[key] = mask
    calyces = {key: mask for key, mask in masks['calyx'].items()
               if any(touches(plane, mask) for plane in fruit.values())}
    candidates = [[cid, pid] for cid, calyx in calyces.items() for pid, mask in masks['pedicel'].items()
                  if touches(calyx, mask)]
    boxes = {}
    for kind, instances in masks.items():
        for key, mask in instances.items():
            x, y, w, h = cv2.boundingRect(mask)
            if not w:
                continue
            l, t, r, b = roi
            boxes[key] = dict(label=kind, bbox_xyxy=[x, y, x+w, y+h],
                              components=components(mask[t:b, l:r]),
                              at_input_edge=x <= l or y <= t or x+w >= r or y+h >= b)
    return dict(matched_fruits=list(fruit), fruit_touching_calyces=list(calyces),
                attachment_candidates=candidates, instances=boxes)


def layer(mask, kind, box, confidence):
    x, y, r, b = box
    tile = mask[y:b, x:r]
    bgra = np.zeros((*tile.shape, 4), np.uint8)
    bgra[..., :3] = COLORS[kind]
    bgra[..., 3] = tile * 105
    ok, encoded = cv2.imencode('.png', bgra)
    if not ok:
        raise ValueError('Cannot encode the segmentation overlay')
    result = dict(bbox_xyxy=box, confidence=confidence,
                  png=base64.b64encode(encoded).decode('ascii'))
    if kind == 'pedicel':
        skeleton = thin(tile)
        result['skeleton_xy'] = [] if skeleton is None else (np.argwhere(skeleton)[:, ::-1] + [x, y]).tolist()
        if skeleton is not None:
            neighbors = cv2.filter2D(skeleton.astype(np.uint8), -1, np.ones((3, 3), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT)
            result['visible_ends_xy'] = (np.argwhere(skeleton & (neighbors == 2))[:, ::-1] + [x, y]).tolist()
    return result


def local_cloud(frame, roi, trace, scene):
    """Include measured samples only, using the existing V5 alignment test."""
    if any(t != frame.timestamp_ns for t in frame.mat_timestamps_ns):
        return dict(status='FRAME_BINDING_MISSING', points=[], skeleton=[])
    if scene == 'SCREEN_RGB_TEST':
        return dict(status='SCREEN_RGB_TEST', points=[], skeleton=[])
    l, t, r, b = roi
    step = max(2, int(np.ceil(np.sqrt((r-l)*(b-t)/1000))))
    y, x = np.ogrid[t:b:step, l:r:step]
    xyz = frame.xyz[t:b:step, l:r:step]
    good, _ = aligned_points(frame.depth[t:b:step, l:r:step], xyz, x, y, frame.k)
    path = np.asarray((trace or {}).get('centerline_xy') or [], dtype=int)
    skeleton = []
    if path.size:
        u, v = path.T
        along = frame.xyz[v, u]
        valid, _ = aligned_points(frame.depth[v, u], along, u, v, frame.k)
        skeleton = [point.tolist() if valid[i] else None for i, point in enumerate(along)]
    return dict(status='ALIGNED_RESEARCH_SAMPLES' if good.any() else 'DEPTH_UNAVAILABLE',
                points=xyz[good].tolist(), skeleton=skeleton)


class Segmenters:
    def __init__(self, device):
        self.device = device
        self.models = {}

    def predict(self, key, rgb, region):
        if key not in self.models:
            os.environ.setdefault('YOLO_CONFIG_DIR', str(RUNTIME / 'ultralytics-v62-live'))
            import torch
            from ultralytics import YOLO
            if self.device == 'auto':
                self.device = '0' if torch.cuda.is_available() else 'cpu'
            model = YOLO(str(CHECKPOINTS[key].validate()), task='segment')
            if model.names != {0: 'fruit', 1: 'calyx', 2: 'pedicel'} or model.task != 'segment':
                raise ValueError('V6 segmentation class map differs from the checkpoint contract')
            self.models[key] = model
        model = self.models[key]
        l, t, r, b = region
        crop = cv2.cvtColor(rgb[t:b, l:r], cv2.COLOR_RGB2BGR)
        result, = model.predict(crop, device=self.device, save=False, **INFERENCE)
        if tuple(result.orig_shape) != crop.shape[:2]:
            raise ValueError('V6 inference source shape mismatch')
        masks = {kind: {} for kind in COLORS}
        scores = {}
        if result.masks is not None:
            planes = result.masks.data.cpu().numpy()
            boxes = result.boxes.data.cpu().numpy()
            if planes.shape[1:] != crop.shape[:2] or len(planes) != len(boxes):
                raise ValueError('V6 retina masks do not match input pixels')
            for i, (plane, row) in enumerate(zip(planes, boxes)):
                tile = plane > .5
                if tile.any():
                    key = f'mask-{i}'
                    mask = np.zeros(rgb.shape[:2], np.uint8)
                    mask[t:b, l:r] = tile
                    masks[model.names[int(row[5])]][key] = mask
                    scores[key] = float(row[4])
        return masks, scores


def prediction(metadata, key):
    match = next((row for row in metadata['predictions'] if row['prediction_id'] == key), None)
    if match is None or match.get('class_name') != RIPE:
        raise ValueError('Select a ripe Laboro detection from the current frame')
    if metadata['detector'].get('sha256') != DIGEST or match['surface']['frame_id'] != metadata['frame_id']:
        raise ValueError('Laboro evidence does not belong to this frame')
    return match


def require_frame(frame, metadata, require_stereo):
    stamp = frame.timestamp_ns
    if (frame.frame_id != metadata['frame_id'] or str(stamp) != metadata['timestamp_ns']
            or not frame.frame_id.startswith(metadata['camera']['session_id'] + '-')
            or metadata['camera']['intrinsics'] != asdict(frame.k)
            or tuple(metadata['mat_timestamps_ns']) != (str(stamp),) * 3
            or frame.mat_timestamps_ns != (stamp,) * 3):
        raise ValueError('V6.2 requires exact left RGB, depth and XYZ frame binding')
    if require_stereo and (frame.right_rgb is None or frame.right_timestamp_ns != stamp
                           or metadata.get('right_timestamp_ns') != str(stamp)
                           or not metadata['camera'].get('stereo_calibration')):
        raise ValueError('Waiting for a fresh stereo frame with right RGB and calibration')


def write_observation(folder, frame, metadata, report, masks, decision, slot):
    Image.fromarray(frame.rgb).save(folder / 'left.png')
    names = ['left.png', 'depth_m.npy', 'xyz_m.npy', 'masks.npz']
    if frame.right_rgb is not None:
        Image.fromarray(frame.right_rgb).save(folder / 'right.png')
        names.append('right.png')
    np.save(folder / 'depth_m.npy', frame.depth, allow_pickle=False)
    np.save(folder / 'xyz_m.npy', frame.xyz, allow_pickle=False)
    arrays = {f'{model}/{kind}/{key}': mask for model, groups in masks.items()
              for kind, instances in groups.items() for key, mask in instances.items()}
    np.savez_compressed(folder / 'masks.npz', **arrays)
    public_report = deepcopy(report)
    for model in public_report.get('models', {}).values():
        for item in model['layers'].values():
            item.pop('png', None)
    write_json(folder / 'observation.json', dict(
        schema='totet.v62.live_observation_v1', data_kind=report['data_kind'], frame_id=frame.frame_id,
        timestamp_ns=str(frame.timestamp_ns), mat_timestamps_ns=metadata['mat_timestamps_ns'],
        right_timestamp_ns=metadata.get('right_timestamp_ns'), capture_utc=metadata['captured_utc'],
        camera=metadata['camera'], session_id=metadata['camera']['session_id'],
        capture_metrics=metadata.get('metrics'), depth_quality=metadata.get('depth_quality'),
        resources=metadata.get('resources'),
        target_id=decision['target_id'] if decision else None, pilot_slot=slot, episode=decision,
        frame_report=public_report, mask_array_keys=sorted(arrays),
        files={name: dict(sha256=file_sha256(folder / name), bytes=(folder / name).stat().st_size)
               for name in names}, **FLAGS))


class LiveStudy:
    """Store camera evidence and feed the matching review to the existing V2 contract."""
    def __init__(self, device, *, root=RUNTIME / 'v62_episodes', predict_masks=None, clock=monotonic):
        self.root = root
        self.clock = clock
        self.lock = RLock()
        self.owner = None
        self.generation = None
        self.episode = None
        self.scene = None
        self.directory = None
        self.anchor_slot = None
        self.used_slots = set()
        self.request_started = None
        self.cache = None
        self.timings = {mode: deque(maxlen=60) for mode in MODES}
        self.segment = predict_masks or Segmenters(device).predict
        self.slots = {slot['capture_id']: slot for slot in json.loads(PILOT.read_bytes())['captures']}

    def release(self):
        self.owner = self.episode = self.cache = self.scene = self.directory = None
        self.anchor_slot = self.request_started = None
        self.used_slots.clear()

    def enable(self, lease, generation):
        if self.generation != generation:
            self.release()
        if self.owner not in (None, lease):
            raise PermissionError('Another dashboard tab owns the V6.2 study')
        self.owner, self.generation = lease, generation

    def require(self, lease, generation):
        if self.owner != lease or self.generation != generation:
            raise PermissionError('Enable Active Vision on this camera session')

    def snapshot(self):
        return dict(episode=self.episode.snapshot() if self.episode else None,
                    directory=str(self.directory) if self.directory else None, **FLAGS)

    def scene_for(self, payload, source_kind):
        if source_kind != 'ZED2_LIVE':
            return 'SAVED_RGBD_REPLAY'
        scene = payload.get('scene')
        if not isinstance(scene, str) or scene not in SCENES:
            raise ValueError('Choose the type of scene before recording')
        return scene

    def slot(self, key, *, context, scene):
        if key is None or key == '':
            return None
        if (scene != 'REAL_FRUIT_OPERATOR_DECLARED' or not isinstance(key, str)
                or key not in self.slots or key in self.used_slots):
            raise ValueError('Select an unused pilot slot only for a real-fruit scene')
        slot = self.slots[key]
        if (slot['fruit_id'] is None) != context:
            raise ValueError('Pilot slot does not match the observation role')
        if not context and self.episode and (self.anchor_slot is None or (
                slot['fruit_id'], slot['plant_id'], slot['session_id']) != (
                self.anchor_slot['fruit_id'], self.anchor_slot['plant_id'], self.anchor_slot['session_id'])):
            raise ValueError('Pilot views must refer to the same planned fruit and session')
        return {name: slot[name] for name in ('capture_id', 'plant_id', 'session_id', 'fruit_id',
                                               'view_id', 'capture_role', 'split_group_id')}

    def preview(self, frame, metadata, detection, mode, scene):
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError('Unknown V6.2 comparison mode')
        key = (frame.frame_id, detection['prediction_id'], mode, scene)
        if self.cache and self.cache[0] == key:
            return self.cache[1:]
        start = perf_counter()
        width, height = frame.k.width, frame.k.height
        full = (0, 0, width, height)
        roi = tuple(research_roi(detection['bbox_xyxy'], width, height))
        l, t, r, b = detection['bbox_xyxy']
        source_hash = digest_rgb(frame.rgb)
        binding = Binding(metadata['camera']['session_id'], metadata.get('scene_revision', 0),
                          frame.frame_id, str(frame.timestamp_ns), detection['prediction_id'], (width, height))
        laboro = ModelEvidence('laboro', DIGEST, binding, Transform.identity((width, height)), None, 'VALID')
        harvest = metadata.get('harvest') or {}
        if harvest.get('frame_id') != frame.frame_id or harvest.get('timestamp_ns') != str(frame.timestamp_ns):
            harvest = {}
        cnn = next((row.get('cnn_control') for row in harvest.get('fruits', ())
                    if row['prediction_id'] == detection['prediction_id']), None)
        report = dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns), source_sha256=source_hash,
                      data_kind=scene, locked_target_id=self.episode.target_id if self.episode else None,
                      identity_scope='FRAME_LOCAL_REVIEW_CANDIDATE',
                      detection=detection, fruit_wh_px=[r-l, b-t], roi=roi, models={},
                      cnn_control=cnn, wur_context=harvest.get('wur_structures', []), **FLAGS)
        all_masks = {}
        adaptive_outputs = None
        if mode in ADAPTIVE_MODES:
            study, adaptive_outputs = adaptive_search(detection['bbox_xyxy'], frame.rgb, self.segment,
                                                       fallback=ADAPTIVE_MODES[mode])
            report['adaptive_v63'] = study
            if study['final_roi']:
                roi = study['final_roi']
                report['roi'] = roi
        for model_key in adaptive_outputs if adaptive_outputs is not None else MODES[mode]:
            spec = CHECKPOINTS[model_key]
            region = roi if spec.variant == 'roi' else full
            started = perf_counter()
            masks, scores = (adaptive_outputs[model_key] if adaptive_outputs is not None else
                             self.segment(model_key, frame.rgb, region))
            x, y, right, bottom = region
            evidence = ModelEvidence('v6_seg', spec.sha256, binding,
                                     Transform((width, height), region, (right-x, bottom-y),
                                               (right-x, bottom-y), (0, 0)), None, 'VALID')
            fusion = fuse(laboro, RIPE, detection['bbox_xyxy'], segmentation=evidence, masks=masks)
            diagnostic = mask_evidence(masks, region, detection['bbox_xyxy'])
            layers = {mid: layer(masks[attrs['label']][mid], attrs['label'], attrs['bbox_xyxy'], scores[mid])
                      for mid, attrs in diagnostic['instances'].items()}
            trace = fusion.get('trace')
            report['models'][model_key] = dict(
                checkpoint=spec.metadata(), input_kind='DIGITAL_ROI' if spec.variant == 'roi' else 'SOURCE_FULL_FRAME',
                diagnostic=diagnostic, layers=layers, fusion=fusion,
                cloud=local_cloud(frame, roi, trace, scene), processing_ms=(perf_counter()-started)*1000)
            all_masks[model_key] = masks
        elapsed = (perf_counter()-start)*1000
        limit = self.timings[mode]
        limit.append(elapsed)
        p50, p95 = np.percentile(limit, [50, 95])
        report['timing'] = dict(last_ms=elapsed, p50_ms=float(p50), p95_ms=float(p95), samples=len(limit),
                                equivalent_fps=1000 / p50 if p50 > 0 else None)
        self.cache = None if report.get('adaptive_v63', {}).get('deadline_exceeded') else (key, report, all_masks)
        return report, all_masks

    def save_view(self, root, frame, metadata, report, masks, decision, slot, current):
        target, stage = safe_directory(root, frame.frame_id)
        try:
            write_observation(stage, frame, metadata, report, masks, decision, slot)
            current()
            return publish(stage, target)
        finally:
            if stage.is_dir():
                shutil.rmtree(stage)

    def action(self, lease, generation, payload, source_kind, get_frame, current):
        with self.lock:
            action = payload.get('action')
            if action == 'enable':
                self.enable(lease, generation)
                slots = [{key: row[key] for key in ('capture_id', 'fruit_id', 'capture_role')}
                         for row in self.slots.values()]
                return dict(enabled=True, pilot_slots=slots, modes=list(MODES), **self.snapshot())
            self.require(lease, generation)
            if action == 'disable':
                self.release()
                return dict(enabled=False, **self.snapshot())
            if action == 'release':
                self.episode = self.cache = self.directory = self.anchor_slot = self.request_started = None
                return self.snapshot()
            if action in ('request', 'poll', 'save'):
                if not self.episode:
                    raise ValueError('Lock a ripe target first')
                if action == 'request':
                    previous = self.episode.snapshot()['request_id']
                    decision = self.episode.request()
                    if previous != decision['request_id']:
                        self.request_started = self.clock()
                elif action == 'poll':
                    self.episode.poll()
                else:
                    current()
                    write_json(self.directory / f'episode-{uuid4().hex[:12]}.json', self.snapshot())
                return self.snapshot()
            if action not in ('preview', 'lock', 'observe', 'context'):
                raise ValueError('Unknown V6.2 study operation')
            frame, metadata, received = get_frame(payload.get('frame_id'))
            require_frame(frame, metadata, source_kind == 'ZED2_LIVE')
            scene = self.scene if self.episode else self.scene_for(payload, source_kind)
            if action == 'context':
                if self.episode:
                    raise ValueError('Save pilot context from scan mode before locking a fruit')
                slot = self.slot(payload.get('pilot_slot'), context=True, scene=scene)
                path = self.save_view(self.root / 'context', frame, metadata,
                                      dict(data_kind=scene), {}, None, slot, current)
                if slot:
                    self.used_slots.add(slot['capture_id'])
                return dict(context_directory=str(path), **self.snapshot())
            if action == 'lock' and self.episode:
                raise ValueError('Release the existing fruit before locking another')
            if action == 'observe' and (not self.episode or not payload.get('request_id')
                    or self.episode.snapshot()['request_id'] != payload['request_id']):
                raise ValueError('Open a current V2 observation request')
            match = prediction(metadata, payload.get('prediction_id')) if payload.get('prediction_id') else None
            if match is None and action != 'observe':
                raise ValueError('Select a ripe Laboro detection')
            if (self.episode and frame.frame_id == self.episode.views[0]['frame_id'] and match
                    and match['prediction_id'] != self.episode.target_id):
                raise ValueError('This anchor frame is locked to another fruit')
            report, masks = (self.preview(frame, metadata, match, payload.get('mode', 'a_roi'), scene)
                             if match else (dict(frame_id=frame.frame_id, data_kind=scene, models={}), {}))
            if action == 'preview':
                current()
                return dict(report=report, **self.snapshot())
            slot = self.slot(payload.get('pilot_slot'), context=False, scene=scene)
            if action == 'lock':
                episode = ReviewEpisode(frame_id=frame.frame_id, target_id=match['prediction_id'],
                                        detection=match, source_sha256=report['source_sha256'], clock=self.clock)
                episode.views[0]['source_capture_timestamp'] = str(frame.timestamp_ns)
                target, stage = safe_directory(self.root, episode.core.episode_id)
                try:
                    report = dict(report, locked_target_id=episode.target_id, identity_scope='LOCKED_INITIAL_DETECTION')
                    self.save_view(stage, frame, metadata, report, masks, episode.snapshot(), slot, current)
                    current()
                    self.directory = publish(stage, target)
                finally:
                    if stage.is_dir():
                        shutil.rmtree(stage)
                self.episode, self.scene, self.anchor_slot = episode, scene, slot
            else:
                episode = self.commit_observation(frame, metadata, received, match, report, masks, payload, slot, current)
                self.episode = episode
            if slot:
                self.used_slots.add(slot['capture_id'])
            return dict(report=report, **self.snapshot())

    def commit_observation(self, frame, metadata, received, match, report, masks, payload, slot, current):
        if not self.episode or self.episode.snapshot()['request_id'] != payload.get('request_id') or not payload.get('request_id'):
            raise ValueError('Open a current V2 observation request')
        if self.request_started is None or received < self.request_started:
            raise ValueError('Freeze a new frame captured after the observation request')
        anchor, *rest = self.episode.views
        last_stamp = max(int(view['source_capture_timestamp']) for view in [anchor, *rest])
        if not frame.frame_id.startswith(anchor['frame_id'].rsplit('-', 1)[0] + '-') or frame.timestamp_ns <= last_stamp:
            raise ValueError('Observation must be a newer frame from the locked camera session')
        reviewer, note = payload.get('reviewer', ''), payload.get('note', '')
        if not all(isinstance(text, str) and len(text) <= limit for text, limit in ((reviewer, 120), (note, 800))):
            raise ValueError('Invalid identity review text')
        identity = payload.get('identity', 'UNKNOWN')
        if identity not in ('UNKNOWN', 'DIFFERENT', SAME):
            raise ValueError('Select an identity review result')
        if identity == SAME and (not match or not reviewer.strip() or not note.strip() or payload.get('ripe') is not True):
            raise ValueError('Reconfirm identity and ripeness with a selected detection, reviewer and note')
        view_kind = payload.get('view_kind')
        if view_kind not in (NATIVE, 'DIGITAL_ROI'):
            raise ValueError('Select the source view type')
        study = deepcopy(self.episode)
        model_key = next(iter(report['models']), None)
        research = None
        if model_key:
            model = report['models'][model_key]
            research = dict(model['fusion'], checkpoint_id=model_key, checkpoint_sha256=model['checkpoint']['sha256'],
                            input_kind=model['input_kind'], mask_ids=list(model['layers']))
        next_state = study.observe(request_id=payload['request_id'], frame_id=frame.frame_id,
                                   source_sha256=report.get('source_sha256') or digest_rgb(frame.rgb),
                                   detection=match, identity_status=identity, reviewer=reviewer, identity_note=note,
                                   view_kind=view_kind, capture_timestamp=str(frame.timestamp_ns), research=research)
        report['identity_scope'] = next_state['view_history'][-1]['status']
        if next_state['request_id'] and next_state['request_id'] != payload['request_id']:
            next_request_time = self.clock()
        else:
            next_request_time = None
        self.save_view(self.directory, frame, metadata, report, masks, next_state, slot, current)
        self.request_started = next_request_time
        return study
