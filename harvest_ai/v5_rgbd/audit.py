"""Revisit saved V5.0 detections without opening the camera or dataset."""

from collections import Counter
import csv
import json

import numpy as np
from PIL import Image

from . import FLAGS
from .engine import DIGEST, Detector, sha256
from .geometry import Intrinsics, bind_frame, box_in_source, surface
from .samples import FRAME_ID, RUNTIME, load_sample, publish, safe_directory, write_json


def audit_run(run, name, device):
    target, stage = safe_directory(RUNTIME/'audits', name)
    frames_file = run/'frames.json'
    frames = json.loads(frames_file.read_bytes())
    result_file = run/'result.json'
    sample_name = json.loads(result_file.read_bytes())['sample']
    if not isinstance(sample_name, str) or not FRAME_ID.fullmatch(sample_name):
        raise ValueError('The saved run does not identify one native RGB-D sample')
    source, manifest, saved, sample_hash = load_sample(run/'samples'/sample_name)
    frame_id = manifest['frame_id']
    k = Intrinsics(**manifest['camera']['intrinsics'])
    shape = (k.height, k.width)
    rgb = np.asarray(Image.open(source/'left.png'))
    frame = bind_frame(frame_id, int(manifest['timestamp_ns']), 0,
                       tuple(int(v) if v is not None else None for v in manifest['mat_timestamps_ns']),
                       k, rgb, np.load(source/'depth_m.npy', allow_pickle=False),
                       np.load(source/'xyz_m.npy', allow_pickle=False), unit='m')
    rows, revised = [], []
    if len({m['frame_id'] for m in frames}) != len(frames):
        raise ValueError('Duplicate source frames in legacy log')
    for meta in frames:
        if ((meta['camera']['intrinsics']['height'], meta['camera']['intrinsics']['width']) != shape
                or meta['detector']['sha256'] != DIGEST):
            raise ValueError('Unexpected native resolution or model in legacy log')
        predictions = meta['predictions']
        if meta['frame_id'] == frame_id and predictions != saved['predictions']:
            raise ValueError('Legacy log and saved predictions differ')
        for index, p in enumerate(predictions):
            roi = p['surface']
            box = p['bbox_xyxy']
            if roi['frame_id'] != meta['frame_id'] or box_in_source(box, shape, shape) != box:
                raise ValueError('Source coordinate or frame binding mismatch')
            test = None
            if meta['frame_id'] == frame_id:
                other_boxes = [r['bbox_xyxy'] for i, r in enumerate(predictions) if i != index]
                test = surface(frame, box, other_boxes)
                if test['status'] != roi['status'] or test['reason'] != roi['reason']:
                    raise ValueError('Saved raw frame no longer reproduces V5.0 geometry decision')
                revised.append(dict(prediction_id=p['prediction_id'], box=box, **test))
            tolerance = (test or {}).get('tolerance_m')
            passes = []
            if roi['status'] == 'DEPTH_INVALID':
                if roi['reason'] == 'INSUFFICIENT_ALIGNED_PIXELS':
                    if roi['valid_pixels'] < 12:
                        passes.append('ROI_TOO_FEW_ALIGNED_PIXELS')
                    if roi['valid_fraction'] < .55:
                        passes.append('ROI_ALIGNED_FRACTION_LOW')
                if roi['reason'] == 'DISPERSED_OR_COMPETING_DEPTH':
                    if roi['near_fraction'] >= .12:
                        passes.append('NEAR_LAYER_MIX')
                    if roi['far_fraction'] >= .20:
                        passes.append('FAR_LAYER_MIX')
                    if roi['depth_mad_m'] > .030 or (tolerance is not None and roi['depth_mad_m'] > tolerance*.5):
                        passes.append('DEPTH_MAD_HIGH')
            rows.append(dict(frame_id=meta['frame_id'], prediction_id=p['prediction_id'],
                             bbox_xyxy=box, class_name=p['class_name'], confidence=p['confidence'],
                             status=roi['status'], reason=roi['reason'], reasons_established_by_log=passes,
                             valid_fraction=roi['valid_fraction'], valid_pixels=roi['valid_pixels'],
                             roi_pixels=roi['roi_pixels'], overlap_fraction=roi['overlap_fraction'],
                             depth_mad_m=roi['depth_mad_m'], near_fraction=roi['near_fraction'],
                             far_fraction=roi['far_fraction'], layer_fraction=roi['layer_fraction'],
                             median_m=test['depth_median_m'] if test else None,
                             cluster_count=test['depth_clusters']['count'] if test and test['depth_clusters'] else None,
                             exact_reason_codes=test['reason_codes'] if test else None,
                             source='RAW_SAVED_FRAME' if test else 'LEGACY_LOG'))
    current = Detector(device).predict(frame)
    old = saved['predictions']
    exact = len(current) == len(old) and all(p['class_name'] == q['class_name'] for p, q in zip(current, old))
    max_delta = max((max(abs(a-b) for a, b in zip(p['bbox_xyxy'], q['bbox_xyxy']))
                     for p, q in zip(current, old)), default=None) if exact else None
    result = dict(source_files={'frames.json_sha256': sha256(frames_file),
                                'manifest.json_sha256': sample_hash},
                  frames=len(frames), predictions=len(rows), source_resolution=[k.width, k.height],
                  reason_counts=dict(Counter(row['reason'] or 'VALID' for row in rows)),
                  supported_subreason_counts=dict(Counter(code for row in rows for code in row['reasons_established_by_log'])),
                  log_rows_without_exact_subreason=sum(row['reason'] and not row['reasons_established_by_log']
                                                      for row in rows if row['source'] == 'LEGACY_LOG'),
                  raw_recomputed=len(revised),
                  native_replay=dict(old_boxes=len(old), new_boxes=len(current), max_box_delta_px=max_delta,
                                     status='PASS' if exact and (max_delta is None or max_delta <= 1) else 'FAIL',
                                     device=device, inference_frames=1),
                  positive_control='ABSENT_ROOM_SCENE', **FLAGS)
    write_json(stage/'audit.json', dict(summary=result, raw_details=revised, rows=rows))
    with (stage/'boxes.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return publish(stage, target)
