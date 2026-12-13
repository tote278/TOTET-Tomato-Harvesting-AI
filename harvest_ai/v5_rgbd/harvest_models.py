"""Pinned support models using the existing WUR and CNN inference paths."""

from collections import defaultdict
import importlib
import json
import os
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from . import FLAGS
from .engine import DIGEST, ROOT, WEIGHTS, sha256
from .harvest import RIPE, FruitTracks, propose_branches, rank_fruits, research_roi
from .measurement import iou

WUR_CONFIG = ROOT/'harvest_ai/configs/wur_end_to_end_v1.json'
WUR_CONFIG_SHA = 'a50a1e47e180766545b8f00a2c6e7a42ee076dc74f72f5a320e00d6731ca2f93'
EXPERIMENT = ROOT/'experiments/ripeness_yolo_vs_cnn'
CNN = EXPERIMENT/'runs/cnn_v1/best.pt'
CNN_SHA = 'd90f799bf27a0b4481594ee6069eb44e9b7693dcd9f697d0c4c56d817922cf4e'
POSE_PER_PART = 2
RIPE_ROIS_PER_FRAME = 12


def local_module(directory, name):
    # Legacy executable modules use sibling imports. Keep their search path scoped to import time.
    sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.remove(str(directory))
    if not os.path.samefile(module.__file__, directory/f'{name}.py'):
        raise ImportError(f'Unexpected local module origin: {name}')
    return module


def inventory_models():
    if sha256(WUR_CONFIG) != WUR_CONFIG_SHA:
        raise ValueError('WUR config digest changed')
    wur = json.loads(WUR_CONFIG.read_bytes())
    models = dict(laboro=dict(path=str(WEIGHTS.relative_to(ROOT)), sha256=DIGEST),
                  cnn=dict(path=str(CNN.relative_to(ROOT)), sha256=CNN_SHA), **wur['models'])
    for name, spec in models.items():
        checkpoint = (ROOT/spec['path']).resolve()
        if not checkpoint.is_relative_to(ROOT) or checkpoint.suffix != '.pt' or not checkpoint.is_file():
            raise ValueError(f'Missing local checkpoint: {name}')
        if sha256(checkpoint) != spec['sha256']:
            raise ValueError(f'Checkpoint SHA mismatch: {name}')
    return dict(models=models, wur_parameters=wur['parameters'], wur_config_sha256=WUR_CONFIG_SHA, **FLAGS)


class HarvestVision:
    def __init__(self, device, *, cnn_compare=False):
        self.inventory = inventory_models()
        self.wur = local_module(ROOT/'harvest_ai/scripts', 'wur_end_to_end')
        self.config = self.wur.read_config(WUR_CONFIG)[1]
        evidence = {name: dict(spec, path=str(ROOT/spec['path']))
                    for name, spec in self.inventory['models'].items() if name not in ('cnn', 'laboro')}
        self.models = self.wur.OfflineModels(evidence, self.config, device)
        self.cnn = None
        if cnn_compare:
            import torch

            self.torch = torch
            self.cnn_pipeline = local_module(EXPERIMENT, 'pipeline')
            self.cnn_core = local_module(EXPERIMENT, 'core')
            self.cnn_cfg = json.loads((EXPERIMENT/'config.json').read_bytes())
            self.cnn_device = torch.device('cpu' if device == 'cpu' else f'cuda:{device}')
            self.cnn = self.cnn_pipeline.model_create(self.cnn_cfg).to(self.cnn_device)
            checkpoint = torch.load(CNN, map_location=self.cnn_device, weights_only=True)
            if (checkpoint['config']['cnn'] != self.cnn_cfg['cnn']
                    or tuple(self.cnn_cfg['source_classes']) != self.cnn_core.SOURCE_CLASSES):
                raise ValueError('CNN architecture or class semantics changed')
            self.cnn.load_state_dict(checkpoint['state_dict'])
            self.cnn.eval()
        self.scope = None
        self.track = None
        self.last_ns = 0

    def structure_predictions(self, rgb, roi_boxes, timed):
        detected = timed('wur_detect', self.models.detect, rgb)
        names = ('tomato', 'main_stem', 'peduncle', 'petiole')
        structures = [dict(d, class_name=names[d['class_id']]) for d in detected]
        pose_inputs = []
        for part in (2, 3):
            relevant = [d for d in detected if d['class_id'] == part]
            # Context overlap allocates inference budget. The WUR confidence/NMS/association thresholds are unchanged.
            relevant.sort(key=lambda d: -max((iou(d['bbox_xyxy_px'], r) for r in roi_boxes), default=0.))
            pose_inputs.extend(relevant[:POSE_PER_PART])
        inferred = self.wur.infer_image(rgb, lambda _: pose_inputs,
                                        lambda task, crop: timed(task, self.models.pose, task, crop), self.config)
        pose_regions = inferred['regions']
        for region in pose_regions:
            # Legacy detection_index indexes pose_inputs. Send the index into the full native overlay.
            region['detection_index'] = next(i for i, row in enumerate(detected)
                                             if row is pose_inputs[region['detection_index']])
        skipped = sum(d['class_id'] in (2, 3) for d in detected)-len(pose_inputs)
        return structures, pose_regions, skipped

    def analyze(self, frame, metadata, revision=0):
        start = perf_counter()
        if frame.frame_id != metadata['frame_id'] or int(metadata['timestamp_ns']) != frame.timestamp_ns:
            raise ValueError('Harvest RGB-D frame binding mismatch')
        scope = metadata['camera']['session_id'], revision
        if scope != self.scope:
            self.track, self.last_ns, self.scope = FruitTracks(), 0, scope
        if frame.timestamp_ns <= self.last_ns:
            raise ValueError('Harvest frame repeated or out of order')
        self.last_ns = frame.timestamp_ns
        fruits = [dict(p) for p in metadata['predictions']]
        if any(p['surface']['frame_id'] != frame.frame_id for p in fruits):
            raise ValueError('Harvest prediction belongs to another frame')
        self.track.update(fruits)
        rgb = Image.fromarray(frame.rgb)
        roi_boxes = [research_roi(p['bbox_xyxy'], *rgb.size) for p in fruits if p['class_name'] == RIPE]
        timings = {name: dict(ms=0., calls=0) for name in ('wur_detect', 'peduncle_pose', 'petiole_pose', 'cnn')}

        def timed(name, call, *args):
            begin = perf_counter()
            result = call(*args)
            timings[name]['ms'] += (perf_counter()-begin)*1000
            timings[name]['calls'] += 1
            return result

        structures, pose_regions, skipped = self.structure_predictions(rgb, roi_boxes, timed)
        if self.cnn is not None and fruits:
            crops = np.stack([self.cnn_core.crop(rgb, p['bbox_xyxy'], self.cnn_cfg['cnn']['size']) for p in fruits])
            probabilities = timed('cnn', self.cnn_pipeline.predict_cnn, self.cnn, crops,
                                  self.cnn_cfg, self.torch, self.cnn_device)
            for fruit, scores in zip(fruits, probabilities):
                fruit['cnn_control'] = dict(class_name=self.cnn_core.SOURCE_CLASSES[int(np.argmax(scores))],
                                            probabilities=scores.tolist(), status='COMPARISON_ONLY')
        processing = perf_counter()
        ripe_count, shared = 0, defaultdict(set)
        for i, fruit in enumerate(fruits):
            fruit.update(branches=[], reason_codes=[], roi_xyxy=None, occlusion_proxy=0.)
            if fruit['class_name'] != RIPE:
                continue
            ripe_count += 1
            if ripe_count > RIPE_ROIS_PER_FRAME:
                fruit['reason_codes'].append('FRAME_ROI_BUDGET')
                continue
            neighbor_boxes = [p['bbox_xyxy'] for j, p in enumerate(fruits) if j != i]
            fruit.update(propose_branches(frame, fruit, neighbor_boxes, structures, pose_regions))
            for branch in fruit['branches']:
                for pixel in branch['centerline_uv']:
                    shared[tuple(pixel)].add(fruit['prediction_id'])
        for fruit in fruits:
            for branch in fruit['branches']:
                if any(len(shared[tuple(p)]) > 1 for p in branch['centerline_uv']):
                    branch.update(neighboring_fruit_risk=True, status='ASSOCIATION_UNKNOWN')
        queue = rank_fruits(fruits)
        timings['roi_queue_ms'] = (perf_counter()-processing)*1000
        return dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns), revision=revision,
                    fruits=fruits, queue=queue, wur_structures=structures, wur_pose=pose_regions,
                    model_timings=timings, processing_ms=(perf_counter()-start)*1000,
                    pose_budget_skipped=skipped,
                    cnn_enabled=self.cnn is not None, inventory=self.inventory,
                    association_status='UNVERIFIED', cut_xyz_m=None, **FLAGS)


def saved_frame(sample_path):
    from .geometry import Intrinsics, bind_frame
    from .samples import load_sample

    source, meta, _, digest = load_sample(sample_path)
    if 'xyz_m.npy' not in meta['files']:
        raise ValueError('Saved V5 sample must include organized XYZ')
    with Image.open(source/'left.png') as image:
        rgb = np.asarray(image)
    frame = bind_frame(meta['frame_id'], int(meta['timestamp_ns']), 0,
                       tuple(int(t) if t is not None else None for t in meta['mat_timestamps_ns']),
                       Intrinsics(**meta['camera']['intrinsics']), rgb,
                       np.load(source/'depth_m.npy', allow_pickle=False),
                       np.load(source/'xyz_m.npy', allow_pickle=False), unit='m')
    return frame, meta, digest


def replay_saved(sample_path, name, device, cnn_compare):
    from .engine import Detector, describe_frame, telemetry
    from .samples import RUNTIME, publish, safe_directory, write_json

    target, stage = safe_directory(RUNTIME/'harvest_replays', name)
    frame, source, digest = saved_frame(sample_path)
    detector = Detector(device)
    models = HarvestVision(detector.device, cnn_compare=cnn_compare)
    result = describe_frame(frame, source['camera'], detector, telemetry(),
                            dict(grab_ms=None, transfer_ms=None, sdk_fps=None), models)
    result.update(source_kind='SAVED_ZED2_FRAME', source_manifest_sha256=digest, physical_accuracy='UNKNOWN')
    write_json(stage/'frame.json', result)
    return publish(stage, target)
