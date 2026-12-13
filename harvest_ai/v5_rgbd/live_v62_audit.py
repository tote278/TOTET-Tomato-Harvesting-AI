"""Run the unchanged V6 trace with prediction masks and frozen reference masks."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import FLAGS
from .engine import sha256
from .harvest import research_roi
from .live_v62 import CHECKPOINTS, COLORS, V6, Segmenters, binary_mask, mask_evidence
from .samples import write_json
from fusion_v6 import trace_pedicel
from metrics_v6 import binary_mask


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return [x, y, x+w, y+h]


def read_reference(row, *, reviewed):
    image_path = V6 / 'review_ripeness0429_v7' / row['image']
    if sha256(image_path) != row['image_sha256']:
        raise ValueError('Referenced source image SHA256 differs')
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert('RGB'))
    h, w = rgb.shape[:2]
    if (w, h) != (row['width'], row['height']):
        raise ValueError('Reference dimensions differ from native oriented pixels')
    masks = {kind: {} for kind in COLORS}
    for obj in row['objects']:
        if obj['label'] in masks and (not reviewed or obj.get('review_decision') == 'accepted'):
            masks[obj['label']][obj['id']] = binary_mask(obj['points'], h, w).astype(np.uint8)
    return rgb, masks


def clip(grid, window):
    l, t, r, b = window
    result = {kind: {} for kind in grid}
    for kind, instances in grid.items():
        for key, mask in instances.items():
            if mask[t:b, l:r].any():
                tile = np.zeros_like(mask)
                tile[t:b, l:r] = mask[t:b, l:r]
                result[kind][key] = tile
    return result


def trace_summary(masks, bbox, window):
    result = trace_pedicel(bbox, masks)
    return dict(status=result['status'], reasons=result['reason_codes'],
                selected=result.get('pedicel_id'), diagnostics=mask_evidence(masks, window, bbox))


def strongest(truth, proposals):
    scores = [(float(np.count_nonzero(truth & mask) / np.count_nonzero(truth | mask)), key)
              for key, mask in proposals.items()]
    iou, key = max(scores, default=(0., None))
    return dict(proposals=len(scores), best_iou=iou, best_id=key if iou > 0 else None)


def trial(segmenters, rgb, masks, ids, windows, *, substitutions=False):
    bbox = bounds(masks['fruit'][ids['fruit']])
    full = (0, 0, rgb.shape[1], rgb.shape[0])
    out = {}
    for key, window in windows.items():
        predicted, _ = segmenters.predict(key, rgb, window)
        reference = masks if window == full else clip(masks, window)
        metrics = {}
        for kind in COLORS:
            reference_mask = masks[kind][ids[kind]]
            l, t, r, b = window
            metrics[kind] = dict(strongest(reference_mask, predicted[kind]),
                                 source_visible=float(reference_mask[t:b, l:r].sum()/reference_mask.sum()))
        outcomes = dict(input_xyxy=list(window), prediction=trace_summary(predicted, bbox, window),
                        reference=trace_summary(reference, bbox, window), metrics=metrics)
        if substitutions:
            outcomes['reference_replacements'] = {
                kind: trace_summary({**predicted, kind: reference[kind]}, bbox, window)
                for kind in COLORS}
        out[key] = outcomes
    return out


def audit(device):
    paths = dict(seed=V6/'review_ripeness0429_v7/reviewed_seed10.json',
                 decisions=V6/'evidence/v611_seed10_operator_completion.json',
                 cohort=V6/'evidence/v62_four_model_evaluation/evaluation.json',
                 targets=V6/'evidence/v62_four_model_evaluation/per_target.csv',
                 source=V6/'review_ripeness0429_v7/review.json')
    documents = {k: json.loads(p.read_bytes()) for k, p in paths.items() if k != 'targets'}
    hashes = {k: sha256(p) for k, p in paths.items()}
    if hashes['seed'] != documents['decisions']['seed_sha256']:
        raise ValueError('Reviewed seed no longer matches its operator receipt')
    segmenters = Segmenters(device)
    prior_frames = {row['image_id']: row for row in documents['cohort']['frames']}
    prior_targets = {}
    with paths['targets'].open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            if row['reference'] == 'AUTO_PROPOSED':
                prior_targets.setdefault(row['image_id'], {}).setdefault(
                    row['target_fruit'], {k: row[f'target_{k}'] for k in COLORS})
    source_rows = {row['id']: row for row in documents['source']['images']}
    common = []
    for key, target_set in prior_targets.items():
        prior = prior_frames[key]
        if prior['original_sha256'] != source_rows[key]['original_sha256']:
            raise ValueError('Common evaluation source receipt mismatch')
        rgb, masks = read_reference(source_rows[key], reviewed=False)
        full = (0, 0, rgb.shape[1], rgb.shape[0])
        windows = {name: tuple(prior['roi_xyxy']) if spec.variant == 'roi' else full
                   for name, spec in CHECKPOINTS.items()}
        for ids in target_set.values():
            common.append(dict(image_id=key, source_ids=ids, models=trial(segmenters, rgb, masks, ids, windows)))
    seed_rows = {row['id']: row for row in documents['seed']['images']}
    reviewed = []
    for row in documents['decisions']['images']:
        cases = [item['recorded'] for item in row['decisions']
                 if item['reference_kind'] == 'RECORDED_TRIPLE_WITH_ACCEPTED_POLYGONS']
        if not cases:
            continue
        rgb, masks = read_reference(seed_rows[row['id']], reviewed=True)
        full = (0, 0, rgb.shape[1], rgb.shape[0])
        for ids in cases:
            windows = dict(a_full=full, a_roi=tuple(research_roi(bounds(masks['fruit'][ids['fruit']]), *full[2:])))
            reviewed.append(dict(image_id=row['id'], reference_ids=ids,
                                 models=trial(segmenters, rgb, masks, ids, windows, substitutions=True)))

    def summarize(rows, keys):
        return {key: {
            'prediction_trace_reasons': dict(Counter((row['models'][key]['prediction']['reasons'] or ['TRACED_2D'])[0]
                                                    for row in rows)),
            'reference_trace_reasons': dict(Counter((row['models'][key]['reference']['reasons'] or ['TRACED_2D'])[0]
                                                   for row in rows)),
            'no_pedicel_proposals': sum(row['models'][key]['metrics']['pedicel']['proposals'] == 0 for row in rows),
            'pedicel_no_overlap': sum(row['models'][key]['metrics']['pedicel']['best_iou'] == 0 for row in rows),
            'reference_pedicel_truncated': sum(row['models'][key]['metrics']['pedicel']['source_visible'] < 1
                                               for row in rows),
        } for key in keys}

    return dict(status='PASS', input_sha256=hashes, common_reference='AUTO_PROPOSED_SOURCE_POLYGONS',
                seed_reference='OPERATOR_ACCEPTED_DEVELOPMENT_POLYGONS', device=device,
                common_count=len(common), reviewed_count=len(reviewed), common=common, reviewed=reviewed,
                common_summary=summarize(common, CHECKPOINTS), reviewed_summary=summarize(reviewed, ('a_full', 'a_roi')),
                generalization='NOT_EVALUATED', **FLAGS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='0', choices=['0', 'cpu'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).parent / 'runtime/ultralytics-v62-live'))
    write_json(args.output, audit(args.device))
