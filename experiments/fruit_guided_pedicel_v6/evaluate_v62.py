"""Inventory the four trained checkpoints and compare their common r2 validation inputs."""

import argparse
from collections import Counter
import csv
from html import escape
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import yaml

from checkpoints_v62 import CHECKPOINTS
from data_v6 import (PHASH_RADIUS, PROJECT, ROOT, fingerprints, inside, is_near, publish, read_json, rgb,
                     sha, write_json)
from metrics_v6 import average, binary_mask, match, predictions, scores
from pipeline_v6 import INFERENCE, runtime
from source_v61 import group_key

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from fusion_v6 import FLAGS, trace_pedicel
from harvest_ai.v5_rgbd.engine import Detector
from harvest_ai.v5_rgbd.harvest import RIPE, research_roi, thin
from harvest_ai.v5_rgbd.measurement import iou


MASK_STATS = ('metrics/precision(M)', 'metrics/recall(M)', 'metrics/mAP50(M)', 'metrics/mAP50-95(M)')
CLASSES = ('fruit', 'calyx', 'pedicel')
MASK_MATCH_IOU = .50
REFERENCE = 'SOURCE_POLYGONS_AND_AUTO_PROPOSED_VISIBLE_ATTACHMENT'


def tensorboard_summary(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted(run.glob('events.out.tfevents.*'))
    if not files:
        raise ValueError(f'No TensorBoard events in {run.name}')
    events = EventAccumulator(str(run), size_guidance={'scalars': 0}).Reload()
    return dict(files={path.name: sha(path) for path in files}, scalar_tags=events.Tags()['scalars'],
                mask_scalars={tag: [dict(step=s.step, value=s.value) for s in events.Scalars(tag)]
                              for tag in MASK_STATS})


def inventory(spec, YOLO, split_receipt):
    path = spec.validate()
    run = path.parents[1]
    inputs, done = (read_json(run / name) for name in ('v6_inputs.json', 'completed.json'))
    with (run / 'args.yaml').open(encoding='utf-8') as stream:
        args = yaml.safe_load(stream)
    dataset = Path(inputs['dataset']).resolve()
    tier = 'source' if spec.annotation_mode == 'SOURCE_ANNOTATED' else 'auto'
    expected_dataset = ROOT / f'dataset_v611_{tier}_{spec.variant}_r2'
    files = {name: sha(run / name) for name in ('args.yaml', 'results.csv', 'completed.json', 'v6_inputs.json')}
    hashes = {name: sha(path.parent / name) for name in ('best.pt', 'last.pt')}
    manifest_sha, config_sha = sha(dataset / 'manifest.json'), sha(ROOT / 'training_config.json')
    manifest = read_json(dataset / 'manifest.json')
    data = yaml.safe_load((dataset / 'data.yaml').read_text(encoding='utf-8'))
    if (dataset != expected_dataset or manifest_sha != inputs['manifest_sha256']
            or manifest_sha != split_receipt['variants'][f'{tier}_{spec.variant}']['manifest_sha256']
            or manifest['data_sha256'] != sha(dataset / 'data.yaml')
            or Path(data['path']).resolve() != dataset or data['train'] != 'images/train'
            or data['val'] != 'images/val' or data['names'] != dict(enumerate(CLASSES))
            or manifest['annotation_mode'] != inputs['annotation_mode'] or manifest['variant'] != inputs['variant']
            or manifest['v611_gate'] != 'PASS' or manifest['v611_revision'] != 'r2'
            or hashes != done['weights'] or files['results.csv'] != done['metrics_sha256']
            or config_sha != done['training_config_sha256'] or config_sha != inputs['training_config_sha256']
            or Path(args['data']).resolve() != dataset / 'data.yaml' or args['task'] != 'segment'
            or sha(Path(args['model'])) != inputs['pretrained_sha256']):
        raise ValueError(f'Run, data and training receipts differ for {run.name}')
    config = read_json(ROOT / 'training_config.json')
    for key, value in config.items():
        if str(args[key]) != str(value) or inputs['options'][key] != value:
            raise ValueError(f'Inconsistent training option {key} for {run.name}')
    with (run / 'results.csv').open(encoding='utf-8', newline='') as stream:
        history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    model = YOLO(str(path), task='segment')
    ckpt = model.ckpt
    if (model.names != dict(enumerate(CLASSES)) or len(history) != done['epochs_logged']
            or [r['epoch'] for r in history] != list(range(1, len(history) + 1))
            or not all(np.isfinite(list(row.values())).all() for row in history)
            or Path(ckpt['train_args']['data']).resolve() != dataset / 'data.yaml'):
        raise ValueError(f'Checkpoint class, dataset or epoch history mismatch for {run.name}')
    tensorboard = tensorboard_summary(run)
    for tag, values in tensorboard['mask_scalars'].items():
        if (len(values) < len(history) or any(s['step'] != row['epoch']
                or not np.isclose(s['value'], row[tag], rtol=0, atol=6e-6)
                for s, row in zip(values, history)) or not all(np.isfinite(s['value']) for s in values)):
            raise ValueError(f'TensorBoard and epoch CSV disagree for {run.name}: {tag}')
    best_stats = ckpt['train_metrics']
    selected_rows = [int(r['epoch']) for r in history if all(r[key] == best_stats[key] for key in MASK_STATS)]
    return (model, dataset, manifest, dict(spec.metadata(), dataset=dataset.name, run=spec.run_name,
            status='PASS', artifacts_sha256=files, weights_sha256=hashes, manifest_sha256=manifest_sha,
            data_yaml_sha256=sha(dataset / 'data.yaml'), pretrained_sha256=inputs['pretrained_sha256'],
            requested_settings=config, manifest_split_counts=dict(Counter(r['split'] for r in manifest['images'])),
            completion=done, final_csv_row=history[-1], tensorboard=tensorboard,
            checkpoint_metadata=dict(date=ckpt['date'], ultralytics_version=ckpt['version'],
                                     stored_epoch=ckpt['epoch'], optimizer_stripped=ckpt['optimizer'] is None,
                                     names=model.names, train_metrics=best_stats,
                                     matching_csv_epochs=selected_rows)))


def checked_path(dataset, row, kind):
    path = inside(dataset, row[kind])
    if path.parent != dataset / f'{kind}s' / row['split'] or sha(path) != row[f'{kind}_sha256']:
        raise ValueError(f'Image or label integrity check failed: {row[kind]}')
    return path


def cohort(models, audit, protected_groups):
    train, test_hashes, validation = [], set(), {}
    for name, (_, dataset, manifest, _) in models.items():
        val = {}
        for row in manifest['images']:
            if row['split'] == 'test':
                test_hashes.add(row['original_sha256'])
                continue
            checked_path(dataset, row, 'image')
            checked_path(dataset, row, 'label')
            if row['split'] == 'train':
                train.append(row)
            elif row['split'] == 'val' and row['review_image_id'] not in val:
                val[row['review_image_id']] = row
            else:
                raise ValueError(f'Unexpected split or repeated validation parent in {name}')
        validation[name] = val
    train_groups = {r['group'] for r in train}
    train_ids = {r['review_image_id'] for r in train}
    train_hashes = {r['original_sha256'] for r in train}
    train_pixels = [(r['pixel_sha256'], int(r['phash'], 16)) for r in train]
    train_parent_fp = [r['fingerprint'] for r in audit.values()
                       if r['group'] in train_groups and r['split'] != 'test']
    common = sorted(set.intersection(*(set(val) for val in validation.values())))
    accepted, excluded = {}, {}
    for image_id in common:
        rows = {key: val[image_id] for key, val in validation.items()}
        row = rows['a_full']
        source = audit[row['key']]
        identity = ('source_id', 'source_split', 'original_sha256', 'original_name', 'group', 'review_image_id')
        if any(any(other[k] != row[k] for k in identity) for other in rows.values()):
            raise ValueError(f'Common parent identity disagrees: {image_id}')
        if source['sha256'] != row['original_sha256'] or source['split'] != row['source_split']:
            raise ValueError(f'Source audit identity disagrees: {image_id}')
        reasons = []
        if (row['source_split'] == 'test' or row['original_sha256'] in test_hashes
                or row['group'] in protected_groups):
            reasons.append('TEST_MEMBERSHIP_OR_PROTECTED_GROUP')
        if (row['group'] in train_groups or image_id in train_ids or row['original_sha256'] in train_hashes
                or any(is_near(source['fingerprint'], fp) for fp in train_parent_fp)
                or any(is_near((member['pixel_sha256'], int(member['phash'], 16)), fp)
                       for member in rows.values() for fp in train_pixels)):
            reasons.append('TRAIN_ID_GROUP_OR_FINGERPRINT_OVERLAP')
        if reasons:
            excluded[image_id] = reasons
        else:
            accepted[image_id] = rows
    return accepted, dict(intersection=common, exclusions=excluded, train_manifest_rows=len(train),
                          train_parent_ids=len(train_ids), train_filename_groups=len(train_groups),
                          train_group_source_fingerprints=len(train_parent_fp), phash_hamming_radius=PHASH_RADIUS,
                          scene_independence='UNKNOWN')


def paired_image(models, rows):
    full, roi = rows['a_full'], rows['a_roi']
    if (full['objects'] != rows['b_full']['objects'] or roi['objects'] != rows['b_roi']['objects']
            or roi['roi_xyxy'] != rows['b_roi']['roi_xyxy']):
        raise ValueError('Validation reference geometry differs between tiers')
    pixels = {}
    for key, row in rows.items():
        image = rgb(models[key][1] / row['image'])
        if image.size != (row['width'], row['height']):
            raise ValueError(f'EXIF-oriented validation dimensions differ: {row["image"]}')
        pixels[key] = np.asarray(image)
    l, t, r, b = roi['roi_xyxy']
    image = pixels['a_full']
    if (not np.array_equal(image, pixels['b_full']) or not np.array_equal(pixels['a_roi'], pixels['b_roi'])
            or not np.array_equal(image[t:b, l:r], pixels['a_roi'])):
        raise ValueError('Full-frame and ROI images do not share identical parent pixels')
    ref = {obj['id']: obj for obj in roi['objects']}
    truth = {name: {} for name in CLASSES}
    for obj in full['objects']:
        name, key, points = obj['label'], obj['id'], np.array(obj['points'])
        if key in ref:
            if not np.allclose(points, np.asarray(ref[key]['points']) + (l, t), atol=1e-7, rtol=0):
                raise ValueError(f'Crop annotation changed geometry: {key}')
        mask = binary_mask(points, *image.shape[:2])
        if bool(mask[t:b, l:r].any()) != (key in ref) or (key in ref and mask[t:b, l:r].sum() != mask.sum()):
            raise ValueError(f'Crop contains a partially included or unlisted reference instance: {key}')
        truth[name][key] = mask
    return image, truth


def sliced(masks, window):
    l, t, r, b = window
    regions = {kind: {key: mask[t:b, l:r] for key, mask in group.items()} for kind, group in masks.items()}
    return {kind: {key: mask for key, mask in group.items() if mask.any()} for kind, group in regions.items()}


def infer(torch, model, image, window):
    l, t, r, b = window
    bgr = cv2.cvtColor(image[t:b, l:r], cv2.COLOR_RGB2BGR)
    torch.cuda.synchronize()
    start = perf_counter()
    result, = model.predict(bgr, device=0, save=False, **INFERENCE)
    torch.cuda.synchronize()
    wall_ms = (perf_counter() - start) * 1000
    observed = {kind: {f'{kind}-{j}': mask for j, (mask, _, _) in enumerate(predictions(result, kind))
                       if mask.any()} for kind in CLASSES}
    if (tuple(result.orig_shape) != bgr.shape[:2]
            or any(mask.shape != bgr.shape[:2] for group in observed.values() for mask in group.values())):
        raise ValueError('Prediction masks are outside native input geometry')
    return observed, wall_ms


def centerline(mask):
    y, x = np.nonzero(mask)
    if not len(y):
        return np.zeros(mask.shape, dtype=bool)
    region = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    line = thin(mask[region])
    if line is None:
        return None
    output = np.zeros(mask.shape, dtype=bool)
    output[region] = line
    return output


def geometry_metrics(truth, observed):
    overlap, dice = scores(truth, observed)
    gt_line, line = centerline(truth), centerline(observed)
    coverage, continuity = None, None
    if gt_line is not None and gt_line.any() and line is not None:
        distance = cv2.distanceTransform((~line).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        coverage = float((distance[gt_line] <= 2).mean()) if line.any() else 0.
    if line is not None:
        _, _, islands, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
        continuity = float(islands[1:, cv2.CC_STAT_AREA].max() / line.sum()) if line.any() else 0.
    return dict(iou=overlap, dice=dice, centerline_coverage_2px=coverage, skeleton_continuity=continuity)


def compare_masks(truth, observed):
    true_masks, pred_masks = list(truth.values()), list(observed.values())
    matches = dict(match(true_masks, pred_masks))
    metrics, mapping = {}, {}
    for index, (key, mask) in enumerate(truth.items()):
        pred_index = matches.get(index)
        pred_key = list(observed)[pred_index] if pred_index is not None else None
        pred = observed[pred_key] if pred_key is not None else np.zeros_like(mask)
        metric = geometry_metrics(mask, pred)
        if metric['iou'] >= MASK_MATCH_IOU:
            mapping[pred_key] = key
        metrics[key] = dict(metric, matched_prediction=pred_key)
    return metrics, mapping


def bbox(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return (x, y, x + w, y + h)


def trace_metric(lock, observed, mapped, reference):
    result = trace_pedicel(lock, {label: {key: m.astype(bool) for key, m in group.items()}
                                  for label, group in observed.items()})
    decision = 'REFUSED'
    matched = None
    if result['status'] == 'TRACED_2D':
        matched = mapped.get(result['pedicel_id'])
        if reference is None:
            decision = 'UNVERIFIED_REFERENCE'
        elif matched == reference:
            decision = 'REFERENCE_PEDICEL_MATCH'
        elif matched is not None:
            decision = 'DIFFERENT_SOURCE_PEDICEL'
        else:
            decision = 'UNSUPPORTED_PROPOSAL'
    return dict(decision=decision, reasons=result['reason_codes'], trace_mask=result.get('pedicel_id'),
                traced_source_pedicel=matched)


def local_box(box, window):
    l, t, _, _ = window
    return [value - offset for value, offset in zip(box, (l, t, l, t))]


def visible_fraction(mask, window):
    l, t, r, b = window
    return float(mask[t:b, l:r].sum() / mask.sum())


def laboro_lock(detector, image_id, image, truth, proposals):
    rows = detector.predict_rgb(image, image_id)
    ripe = [row for row in rows if row['class_name'] == RIPE]
    selected = max(ripe, key=lambda row: row['confidence'], default=None)
    output = dict(candidate_count=len(rows), ripe_candidates=len(ripe), selected=selected, latency_ms=detector.last_predict_ms)
    if selected is None:
        return dict(output, status='NO_RIPE_DETECTION')
    box = selected['bbox_xyxy']
    window = research_roi(box, image.shape[1], image.shape[0])
    identities = [key for key, mask in truth['fruit'].items() if iou(box, bbox(mask)) >= MASK_MATCH_IOU]
    output.update(window=window, matching_source_fruit_ids=identities)
    if len(identities) != 1 or identities[0] not in proposals:
        return dict(output, status='NO_UNIQUE_TARGET_REFERENCE')
    fid = identities[0]
    proposal = proposals[fid]
    coverage = {part: visible_fraction(truth[part][proposal[part]], window) for part in CLASSES}
    return dict(output, status='SCORABLE' if all(value == 1 for value in coverage.values()) else 'CROP_CLIPS_REFERENCE',
                locked_source_fruit=fid, visible_source_mask_fractions=coverage)


def laboro_training_fingerprints(detector):
    dataset = PROJECT / 'datasets/cherry_tomato'
    manifest = dataset / 'manifest.json'
    if Path(detector.model.ckpt['train_args']['data']).resolve() != dataset / 'data.yaml':
        raise ValueError('Laboro detector training dataset binding differs')
    source_hashes, fingerprints_by_train = set(), []
    for row in read_json(manifest)['images']:
        if row['split'] != 'train':
            continue
        source_hashes.add(row['source_sha256'])
        fingerprints_by_train.append(fingerprints(laboro_image(dataset, row)))
    return source_hashes, fingerprints_by_train, sha(manifest)


def laboro_image(dataset, row):
    path = inside(dataset, row['image'])
    if row['split'] not in ('train', 'val') or path.parent != dataset / f'images/{row["split"]}':
        raise ValueError(f'Invalid Laboro development asset path: {path}')
    if sha(path) != row['output_sha256']:
        raise ValueError(f'Laboro manifest does not bind image bytes: {path}')
    image = rgb(path)
    if image.size != (row['width'], row['height']):
        raise ValueError(f'Laboro EXIF dimensions differ: {path}')
    return image


def montage_panel(rgb_image, masks, title, details, color):
    panel = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    overlay = panel.copy()
    for mask in masks.values():
        overlay[mask.astype(bool)] = color
    panel = cv2.addWeighted(panel, .55, overlay, .45, 0)
    for mask in masks.values():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, color, 2)
        line = centerline(mask)
        if line is not None:
            panel[line] = (255, 255, 255)
    h, w = panel.shape[:2]
    canvas = np.full((342, 288, 3), (24, 24, 24), np.uint8)
    scale = min(272 / w, 264 / h)
    rw, rh = round(w * scale), round(h * scale)
    x, y = (288 - rw) // 2, 34 + (264 - rh) // 2
    canvas[y:y+rh, x:x+rw] = cv2.resize(panel, (rw, rh), interpolation=cv2.INTER_AREA)
    for row, value in enumerate([title, *details]):
        px_y = 23 if not row else 302 + row * 15
        cv2.putText(canvas, value, (9, px_y), cv2.FONT_HERSHEY_SIMPLEX, .49, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def save_montage(output, panels):
    ok, encoded = cv2.imencode('.jpg', np.concatenate(panels, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError(f'Gallery image encoding failed: {output.name}')
    output.write_bytes(encoded.tobytes())


def latency(values):
    return dict(n=len(values), median_ms=float(np.median(values)) if values else None,
                p95_ms=float(np.percentile(values, 95)) if values else None)


def summarize(rows, frames):
    summary = {}
    for key in CHECKPOINTS:
        evaluated = [f['models'][key] for f in frames]
        masks = [m for r in evaluated for m in r['pedicels'].values()]
        tp = sum(r['tp'] for r in evaluated)
        observed = sum(r['observed_pedicels'] for r in evaluated)
        decisions = Counter(r['decision'] for r in rows if r['model'] == key and r['target_pedicel'])
        unresolved = Counter(r['decision'] for r in rows if r['model'] == key and not r['target_pedicel'])
        correct = decisions['REFERENCE_PEDICEL_MATCH']
        wrong = decisions['DIFFERENT_SOURCE_PEDICEL']
        refused = decisions['REFUSED']
        targets = decisions.total()
        attempted = targets - refused
        usable = [f['laboro']['models'][key] for f in frames if 'models' in f['laboro']]
        summary[key] = dict(
            pedicel_tp=tp, pedicel_fp=observed - tp, pedicel_fn=len(masks) - tp, source_pedicels=len(masks),
            pedicel_precision=tp / observed if observed else None, pedicel_recall=tp / len(masks) if masks else None,
            **{field: average([m[field] for m in masks if m[field] is not None])
               for field in ('iou', 'dice', 'centerline_coverage_2px', 'skeleton_continuity')},
            skeleton_coverage_evaluable=sum(m['centerline_coverage_2px'] is not None for m in masks),
            skeleton_continuity_evaluable=sum(m['skeleton_continuity'] is not None for m in masks),
            association_proxy=dict(reference_targets=targets, attempts=attempted, outcomes=dict(decisions),
                                   same_rate=correct / targets if targets else None,
                                   same_among_attempted=correct / attempted if attempted else None,
                                   different_source_rate_among_attempted=wrong / attempted if attempted else None,
                                   refused_rate=refused / targets if targets else None,
                                   unresolved_targets=unresolved.total(), unresolved_outcomes=dict(unresolved)),
            latency=latency([r['latency_ms'] for r in evaluated]),
            laboro_scorable_target_count=len(usable),
            laboro_outcomes=dict(Counter(r['decision'] for r in usable)),
            laboro_latency=latency([r['latency_ms'] for r in usable]))
    return summary


def reference_proposals(sidecar, full, truth):
    if (sidecar['original_name'] != full['key']
            or any(p[category] not in part for p in sidecar['proposals'] for category, part in truth.items())):
        raise ValueError('Source attachment proposal does not bind the validation geometry')
    return {p['fruit']: p for p in sidecar['proposals']}


def analyze_frame(torch, models, detector, image_id, rows, image, truth, proposals, stage):
    row, roi = rows['a_full'], rows['a_roi']['roi_xyxy']
    whole = [0, 0, row['width'], row['height']]
    scored_truth = sliced(truth, roi)
    l, t, r, b = roi
    crop = image[t:b, l:r]
    panels = [montage_panel(crop, scored_truth['pedicel'], 'Source polygons',
                            [f'{image_id} | {len(scored_truth["pedicel"])} pedicel masks'], (56, 210, 119))]
    lock = laboro_lock(detector, image_id, image, truth, proposals)
    frame = dict(image_id=image_id, original_name=row['original_name'], original_sha256=row['original_sha256'],
                 group=row['group'], val_assets={key: dict(image=member['image'], image_sha256=member['image_sha256'],
                                                        label_sha256=member['label_sha256'])
                                                  for key, member in rows.items()},
                 roi_xyxy=roi, native_closeup='NOT_EVALUATED', laboro=lock, models={})
    result_rows = []
    for key, (model, _, _, _) in models.items():
        mode = CHECKPOINTS[key].variant
        window = whole if mode == 'full_frame' else roi
        observed, elapsed = infer(torch, model, image, window)
        scoring = sliced(observed, roi) if mode == 'full_frame' else observed
        metrics, mapped = compare_masks(scored_truth['pedicel'], scoring['pedicel'])
        frame['models'][key] = dict(input_mode=mode, latency_ms=elapsed, pedicels=metrics,
                                    observed_pedicels=len(scoring['pedicel']), tp=len(mapped))
        traces = []
        for fid, fruit_mask in scored_truth['fruit'].items():
            proposal = proposals.get(fid, {})
            ref = proposal.get('pedicel')
            if ref is not None and ref not in scored_truth['pedicel']:
                raise ValueError(f'The common window omits a reference pedicel: {image_id} {fid}')
            fruit_for_lock = truth['fruit'][fid] if mode == 'full_frame' else fruit_mask
            trace = trace_metric(bbox(fruit_for_lock), observed, mapped, ref)
            traces.append(trace['decision'])
            result_rows.append(dict(image_id=image_id, group=row['group'], target_fruit=fid,
                                    target_calyx=proposal.get('calyx'), target_pedicel=ref,
                                    reference='AUTO_PROPOSED' if ref else 'UNRESOLVED', model=key, **trace,
                                    **metrics.get(ref, dict(iou=None, dice=None, centerline_coverage_2px=None,
                                                           skeleton_continuity=None, matched_prediction=None))))
        short = f'{len(mapped)}/{len(metrics)} matches | {traces.count("REFUSED")} refused'
        panels.append(montage_panel(crop, scoring['pedicel'], CHECKPOINTS[key].label,
                                    [short, f'{mode.replace("_", " ")} input | {elapsed:.1f} ms'], (39, 164, 255)))
        if lock['status'] != 'SCORABLE':
            continue
        live_window = lock['window']
        if mode == 'full_frame':
            live, live_elapsed = observed, elapsed
            live_scoring = sliced(observed, live_window)
        else:
            live_scoring, live_elapsed = infer(torch, model, image, live_window)
            live = live_scoring
        truth_roi = sliced(truth, live_window)
        comparison, mapping = compare_masks(truth_roi['pedicel'], live_scoring['pedicel'])
        reference_pedicel = proposals[lock['locked_source_fruit']]['pedicel']
        box = lock['selected']['bbox_xyxy']
        local = box if mode == 'full_frame' else local_box(box, live_window)
        lock.setdefault('models', {})[key] = dict(trace_metric(local, live, mapping, reference_pedicel),
                                                  **comparison[reference_pedicel], latency_ms=live_elapsed)
    save_montage(stage / 'gallery' / f'{image_id}.jpg', panels)
    return frame, result_rows


def evaluate(stage):
    torch, YOLO = runtime()
    gpu = torch.cuda.get_device_name(0)
    if 'RTX 3060' not in gpu:
        raise ValueError(f'Expected RTX 3060 device 0 for this benchmark, found {gpu}')
    split_path = ROOT / 'evidence/v611_training_datasets_r2.json'
    audit_path = ROOT / 'evidence/v61_source_audit.json'
    association_path = ROOT / 'evidence/v611_association.json'
    split = read_json(split_path)
    models = {key: inventory(spec, YOLO, split) for key, spec in CHECKPOINTS.items()}
    audit = read_json(audit_path)['images']
    association = read_json(association_path)['images']
    for _, _, manifest, _ in models.values():
        sources, = manifest['source_reviews']
        if sources['association_audit_sha256'] != sha(association_path) or sources['source_audit_sha256'] != sha(audit_path):
            raise ValueError('Manifest source provenance digests differ from the audited references')
    samples, validation = cohort(models, audit, split['protected_test_groups'])
    if not samples:
        write_json(stage / 'evaluation.json', dict(status='BLOCKED', validation=validation, **FLAGS))
        return
    detector = Detector('0')
    lab_hashes, lab_fingerprints, lab_manifest = laboro_training_fingerprints(detector)
    validation.update(laboro_train_images=len(lab_fingerprints), laboro_manifest_sha256=lab_manifest)
    prepared = []
    for image_id, rows in samples.items():
        full = rows['a_full']
        source = audit[full['key']]
        if (full['original_sha256'] in lab_hashes or any(is_near(source['fingerprint'], fp) for fp in lab_fingerprints)
                or any(is_near((member['pixel_sha256'], int(member['phash'], 16)), fp)
                       for member in rows.values() for fp in lab_fingerprints)):
            validation['exclusions'][image_id] = ['LABORO_TRAIN_HASH_OR_FINGERPRINT_OVERLAP']
            continue
        image, truth = paired_image(models, rows)
        prepared.append((image_id, rows, image, truth, reference_proposals(association[image_id], full, truth)))
    if not prepared:
        write_json(stage / 'evaluation.json', dict(status='BLOCKED', validation=validation, **FLAGS))
        return
    image_id, rows, image, _, _ = prepared[0]
    for _ in range(3):
        detector.predict_rgb(image, image_id)
        for key, (model, _, _, _) in models.items():
            window = rows[key].get('roi_xyxy') or [0, 0, image.shape[1], image.shape[0]]
            infer(torch, model, image, window)
    (stage / 'gallery').mkdir()
    frames, results = [], []
    for image_id, rows, image, truth, proposals in prepared:
        frame, result = analyze_frame(torch, models, detector, image_id, rows, image, truth, proposals, stage)
        frames.append(frame)
        results.extend(result)
    with (stage / 'per_target.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow(dict(row, reasons='; '.join(row['reasons'])))
    validation.update(accepted=[frame['image_id'] for frame in frames],
                      cohort_filename_groups=sorted({frame['group'] for frame in frames}),
                      sealed_roboflow_test_source_members=split['sealed_roboflow_test_source_members'],
                      sealed_laboro_official_test_source_members=split['sealed_laboro_official_test_source_members'])
    write_json(stage / 'checkpoint_inventory.json', {key: record[3] for key, record in models.items()})
    nvidia = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    write_json(stage / 'evaluation.json', dict(status='PASS', scope='COMMON_R2_VALIDATION', reference=REFERENCE,
               confidence=INFERENCE, match_mask_iou=MASK_MATCH_IOU, model_selection='NONE',
               association_physical_truth_status='NOT_EVALUATED', native_closeup_status='NOT_EVALUATED',
               study_inputs_sha256={p.name: sha(p) for p in (split_path, audit_path, association_path)},
               hardware=dict(gpu=gpu, driver=nvidia, torch=torch.__version__, cuda=torch.version.cuda),
               validation=validation, laboro=detector.info, warmup_passes=3,
               laboro_latency=latency([f['laboro']['latency_ms'] for f in frames]),
               summary=summarize(results, frames), frames=frames, **FLAGS))
    body = '\n'.join(f'<figure><a href="gallery/{f["image_id"]}.jpg"><img src="gallery/{f["image_id"]}.jpg" '
                     f'alt="Source and four model masks for {f["image_id"]}"></a>'
                     f'<figcaption>{f["image_id"]} · {escape(f["original_name"])}</figcaption></figure>' for f in frames)
    (stage / 'gallery.html').write_text('''<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V6.2 · Đối chiếu mask cuống validation</title>
<style>body{font:16px/1.4 system-ui;background:#181818;color:#eee;margin:2rem}figure{margin:1.5rem 0}
img{width:100%;max-width:1440px;display:block}a{color:#8dcfff}</style>
<h1>Mask cuống trên cùng cửa sổ validation</h1>
<p>Xanh lá là polygon nguồn, cam là mask dự đoán, trắng là skeleton. Nhấp từng ảnh để xem kích thước đầy đủ.</p>
<p><a href="per_target.csv">Kết quả từng target</a> · <a href="evaluation.json">Biên bản đo</a></p>
''' + body + '\n</html>\n', encoding='utf-8')
    for spec in CHECKPOINTS.values():
        spec.validate()
    print(f'Compared {len(frames)} validation images and {len(results)} target-model rows on {gpu}.')


def laboro_smoke(stage):
    """Run a crop smoke on the first eligible Laboro validation detection with a ripe label."""
    torch, YOLO = runtime()
    detector = Detector('0')
    dataset = PROJECT / 'datasets/cherry_tomato'
    lab_hashes, lab_fingerprints, lab_manifest = laboro_training_fingerprints(detector)
    source_audit = read_json(ROOT / 'evidence/v61_source_audit.json')['images'].values()
    source_groups = {r['group'] for r in source_audit}
    source_hashes = {r['sha256'] for r in source_audit}
    all_fingerprints = lab_fingerprints + [r['fingerprint'] for r in source_audit]
    checked = []
    summary = dict(scope='LABORO_VALIDATION_FUNCTIONAL_SMOKE', status='BLOCKED', checked=checked,
                   laboro=detector.info, laboro_manifest_sha256=lab_manifest,
                   physical_pedicel_gt='NOT_AVAILABLE', native_closeup_status='NOT_EVALUATED', **FLAGS)
    rows = read_json(dataset / 'manifest.json')['images']
    for row in sorted((r for r in rows if r['split'] == 'val'), key=lambda r: r['image']):
        label = inside(dataset, row['label'])
        if label.parent != dataset / 'labels/val' or sha(label) != row['label_sha256']:
            raise ValueError(f'Laboro validation label digest mismatch: {label}')
        w, h = row['width'], row['height']
        ripe_gt = []
        for line in label.read_text(encoding='utf-8').splitlines():
            klass, x, y, width, height = map(float, line.split())
            if klass == 0:
                ripe_gt.append(((x - width/2)*w, (y - height/2)*h, (x + width/2)*w, (y + height/2)*h))
        if not ripe_gt:
            continue
        image = laboro_image(dataset, row)
        fp = fingerprints(image)
        if (row['source_sha256'] in lab_hashes | source_hashes
                or group_key(Path(row['source']).name) in source_groups
                or any(is_near(fp, other) for other in all_fingerprints)):
            checked.append(dict(image=row['image'], status='DUPLICATE_SCREEN_EXCLUSION'))
            continue
        image = np.asarray(image)
        detections = detector.predict_rgb(image, Path(row['image']).stem)
        ripe = [d for d in detections if d['class_name'] == RIPE]
        if not ripe:
            checked.append(dict(image=row['image'], status='NO_RIPE_DETECTION'))
            continue
        lock = max(ripe, key=lambda d: d['confidence'])
        overlap = max(iou(lock['bbox_xyxy'], ref) for ref in ripe_gt)
        if overlap < MASK_MATCH_IOU:
            checked.append(dict(image=row['image'], status='LOCK_WITHOUT_RIPE_BOX_MATCH', ripe_box_iou=overlap))
            continue
        roi = research_roi(lock['bbox_xyxy'], w, h)
        l, t, r, b = roi
        crop = image[t:b, l:r]
        preview = image.copy()
        left, top, right, bottom = map(round, lock['bbox_xyxy'])
        cv2.rectangle(preview, (left, top), (right, bottom), (244, 194, 65), 9)
        cv2.rectangle(preview, (l, t), (r-1, b-1), (60, 238, 151), 9)
        panels = [montage_panel(preview, {}, 'Laboro validation', ['Amber: selected ripe box', 'Green: symmetric digital crop'], (0, 0, 0))]
        outcomes = {}
        for key, spec in CHECKPOINTS.items():
            model = YOLO(str(spec.validate()), task='segment')
            full_frame = spec.variant == 'full_frame'
            observed, elapsed = infer(torch, model, image, [0, 0, w, h] if full_frame else roi)
            scoring = sliced(observed, roi) if full_frame else observed
            box = lock['bbox_xyxy'] if full_frame else local_box(lock['bbox_xyxy'], roi)
            outcomes[key] = dict(**trace_metric(box, observed, {}, None), latency_ms_with_setup=elapsed,
                                 checkpoint_sha256=spec.sha256, predicted_pedicels_in_roi=len(scoring['pedicel']))
            panels.append(montage_panel(crop, scoring['pedicel'], spec.label,
                                        [f'{len(scoring["pedicel"])} pedicel mask(s) in crop',
                                         outcomes[key]['decision'].replace('_', ' ').lower()], (39, 164, 255)))
        checked.append(dict(image=row['image'], status='PASS', ripe_box_iou=overlap))
        summary.update(status='PASS', image=row, locked_target=lock, ripe_box_iou=overlap, roi_xyxy=roi,
                       models=outcomes, gpu=torch.cuda.get_device_name(0))
        save_montage(stage / 'laboro_crop_smoke.jpg', panels)
        break
    write_json(stage / 'receipt.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New directory within V6 evidence')
    parser.add_argument('--laboro-smoke', action='store_true', help='Check single-target crop wiring on Laboro validation')
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT / 'evidence') not in output.parents:
        parser.error('--output must be a new directory within V6 evidence')
    publish(output, laboro_smoke if args.laboro_smoke else evaluate)
    print(output)


if __name__ == '__main__':
    main()
