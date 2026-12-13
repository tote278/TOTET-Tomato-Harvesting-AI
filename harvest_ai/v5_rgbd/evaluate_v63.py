"""Paired development evaluation on the 20 frozen operator-reviewed triples."""

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import FLAGS
from .engine import sha256
from .harvest import research_roi, thin
from .live_v62 import CHECKPOINTS, ROOT, V6, Segmenters, adaptive_search, trace_v63
from .live_v62_audit import bounds, clip, read_reference, strongest
from .samples import publish, safe_directory, write_json
from fusion_v6 import trace_pedicel

EVIDENCE = V6 / 'evidence'
PRIOR = ROOT / 'harvest_ai/reports/v62_live_20261207/trace_audit.json'
VARIANTS = ('a_roi', 'a_full', 'adaptive_roi', 'adaptive_full')


def reviewed_cases():
    paths = dict(seed=V6/'review_ripeness0429_v7/reviewed_seed10.json',
                 operator=EVIDENCE/'v611_seed10_operator_completion.json',
                 independent_membership=EVIDENCE/'v611_association_independent.json',
                 source_audit=EVIDENCE/'v61_source_audit.json', prior=PRIOR)
    data = {key: json.loads(path.read_bytes()) for key, path in paths.items()}
    hashes = {key: sha256(path) for key, path in paths.items()}
    if hashes['seed'] != data['operator']['seed_sha256']:
        raise ValueError('Seed does not match the completed review receipt')
    sealed = {row['id'] for row in data['independent_membership']['selection']}
    if len(sealed) != 24:
        raise ValueError('Independent membership differs from the frozen 24 IDs')
    source = {row['id']: row for row in data['seed']['images']}
    cases = []
    for review in data['operator']['images']:
        row = source[review['id']]
        links = [decision['recorded'] for decision in review['decisions']
                 if decision['reference_kind'] == 'RECORDED_TRIPLE_WITH_ACCEPTED_POLYGONS']
        if not links:
            continue
        if (row['id'] in sealed or data['source_audit']['images'][row['original_name']]['split'] != 'train'
                or review['image_sha256'] != row['image_sha256']):
            raise ValueError('Development case overlaps a protected cohort or differs from the review receipt')
        cases.append((row, links))
    if sum(len(links) for _, links in cases) != 20:
        raise ValueError('Expected exactly 20 development targets')
    return cases, hashes, data['prior']


def coverage(path, skeleton):
    if not path or skeleton is None or not skeleton.any():
        return 0.
    observed = np.zeros(skeleton.shape, np.uint8)
    p = np.asarray(path)
    observed[p[:, 1], p[:, 0]] = 1
    near = cv2.dilate(observed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return float(np.count_nonzero(near & skeleton)/skeleton.sum())


def matching(trace, expected):
    if trace['status'] != 'TRACED_2D':
        return 'REFUSED'
    return 'CORRECT' if trace['pedicel_id'] == expected else 'WRONG'


def prediction_score(result, masks, reference, skeleton, all_reference, link):
    stems = masks.get('pedicel', {})
    best = strongest(reference, stems)
    best_skeleton = thin(stems[best['best_id']]) if best['best_id'] else None
    observed = result.get('centerline_xy', [])
    picked = result.get('pedicel_id') if result['status'] == 'TRACED_2D' else None
    chosen = stems.get(picked)
    mask_iou = 0.
    competitor = None
    if chosen is not None:
        def score(right):
            return np.count_nonzero(chosen & right)/np.count_nonzero(chosen | right)
        mask_iou = float(score(reference))
        others = [(score(other), key) for key, other in all_reference.items() if key != link['pedicel']]
        if others and max(others)[0] >= max(.50, mask_iou):
            competitor = max(others)[1]
    return dict(outcome='REFUSED' if chosen is None else
                'CORRECT' if mask_iou >= .50 and competitor is None else 'WRONG',
                best_pedicel_iou=best['best_iou'], selected_pedicel_iou=mask_iou,
                wrong_competing_reference=competitor,
                skeleton_coverage_2px=coverage(observed if chosen is not None else [], skeleton),
                proposal_skeleton_coverage_2px=coverage(
                    np.argwhere(best_skeleton)[:, ::-1].tolist() if best_skeleton is not None else [], skeleton))


def visible_fraction(mask, window):
    if window is None:
        return 0.
    x, y, r, b = window
    return float(mask[y:b, x:r].sum()/mask.sum())


def timed(torch, callback):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = perf_counter()
    value = callback()
    torch.cuda.synchronize()
    return value, dict(elapsed_ms=(perf_counter()-start)*1000,
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       additional_peak_mib=(torch.cuda.max_memory_allocated()-initial)/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def predicted(kind, segmenter, rgb, bbox, fixed, full):
    if kind.startswith('adaptive'):
        report, outputs = adaptive_search(bbox, rgb, segmenter.predict, fallback=kind == 'adaptive_full')
        model = report['selected_model']
        masks = outputs[model][0] if model in outputs else {}
        final_window = full if model == 'a_full' else report['final_roi']
        return report['outcome'], masks, final_window, report
    window = fixed if kind == 'a_roi' else full
    masks, _ = segmenter.predict(kind, rgb, window)
    trace = trace_pedicel(bbox, masks)
    return trace, masks, window, dict(history=[], initial_roi=window, final_roi=window, expansions=0,
                                      fallback_used=False, new_trace_fixed=trace_v63(bbox, masks))


def panel(rgb, window, bbox, mask, trace, title, note):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if mask is not None:
        color = np.asarray([128, 235, 65])
        pixels = mask.astype(bool)
        image[pixels] = (.55*image[pixels]+.45*color).astype(np.uint8)
    scale = min(1., 300./max(image.shape[:2]))
    image = cv2.resize(image, (int(image.shape[1]*scale), int(image.shape[0]*scale)))
    for box, tint in ((window, (255, 184, 43)), (bbox, (68, 195, 255))):
        if box:
            p = np.rint(np.asarray(box)*scale).astype(int)
            cv2.rectangle(image, tuple(p[:2]), tuple(p[2:]), tint, 1)
    for key, color in [('centerline_xy', (255,255,255)), ('hypothesized_gaps_xy', (89,120,255))]:
        paths = [trace.get(key, [])] if key == 'centerline_xy' else trace.get(key, [])
        for path in paths:
            if len(path) >= 2:
                cv2.polylines(image, [np.rint(np.asarray(path)*scale).astype(np.int32)], False, color, 1)
    if trace.get('attachment_xy'):
        cv2.circle(image, tuple(np.rint(np.asarray(trace['attachment_xy'])*scale).astype(int)), 3, (0,255,255), -1)
    for path in trace.get('competing_paths_xy', []):
        for x, y in path:
            cv2.circle(image, (round(x*scale),round(y*scale)), 1, (255,80,179), -1)
    label = np.full((44, image.shape[1], 3), 28, np.uint8)
    cv2.putText(label, title, (6,15), cv2.FONT_HERSHEY_SIMPLEX, .48, (235,235,235), 1, cv2.LINE_AA)
    cv2.putText(label, note[:45], (6,34), cv2.FONT_HERSHEY_SIMPLEX, .34, (155,210,242), 1, cv2.LINE_AA)
    return np.vstack((label, image))


def write_gallery(stage, rows):
    cards = []
    for row in rows:
        outcomes = ' / '.join(f"{mode}: {r['outcome']}" for mode, r in row['models'].items())
        ref = ' / '.join(f"{name}: {r['outcome']}" for name, r in row['reviewed_masks'].items())
        reasons = ', '.join(row['failure_factors']) or 'NONE'
        cards.append(f'<article><h2>{escape(row["id"])}</h2><p>{escape(outcomes)}</p><p>{escape(ref)}</p>'
                     f'<p>{escape(reasons)}</p><img loading="lazy" src="gallery/{row["id"]}.jpg" '
                     f'alt="{escape(row["id"])}. Reviewed mask and four prediction strategies"></article>')
    (stage/'gallery.html').write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>V6.3 · 20 ca development</title><style>body{font:16px system-ui;background:#111a20;color:#f2f4f5;'
        'margin:0;padding:32px}article{border-top:1px solid #49606d;margin:28px 0;padding-top:12px}'
        'h1,h2{margin:0}p{color:#b5c7ce}img{display:block;width:100%;max-width:1500px;height:auto}</style>'
        '<h1>V6.3 · Adaptive ROI và truy vết cuống riêng</h1>'
        '<p>20 ca development. Ô đầu dùng mask được duyệt. Bốn ô tiếp theo dùng dự đoán A.</p>'
        + ''.join(cards), encoding='utf-8')


def summarize(rows):
    metrics = {}
    for key in VARIANTS:
        scores = [row['models'][key] for row in rows]
        p50, p95 = np.percentile([item['runtime']['elapsed_ms'] for item in scores], [50, 95])
        metrics[key] = dict(outcomes=dict(Counter(item['outcome'] for item in scores)),
                            clipped=sum(item['reference_visible_fraction'] < 1 for item in scores),
                            roi_clipped=sum(item['reference_roi_visible_fraction'] is not None
                                            and item['reference_roi_visible_fraction'] < 1 for item in scores),
                            roi_evaluated=sum(item['reference_roi_visible_fraction'] is not None for item in scores),
                            expansions=sum(item['adaptive']['expansions'] for item in scores),
                            fallback_runs=sum(item['adaptive']['fallback_used'] for item in scores),
                            budget_exceeded=sum(item['adaptive'].get('deadline_exceeded', False) for item in scores),
                            mean_best_iou=float(np.mean([item['best_pedicel_iou'] for item in scores])),
                            mean_selected_iou=float(np.mean([item['selected_pedicel_iou'] for item in scores])),
                            mean_skeleton_coverage_2px=float(np.mean([item['skeleton_coverage_2px'] for item in scores])),
                            mean_proposal_skeleton_coverage_2px=float(np.mean(
                                [item['proposal_skeleton_coverage_2px'] for item in scores])),
                            p50_ms=float(p50), p95_ms=float(p95),
                            peak_allocated_mib=max(item['runtime']['peak_allocated_mib'] for item in scores),
                            peak_reserved_mib=max(item['runtime']['peak_reserved_mib'] for item in scores))
    return metrics


def run(stage, torch):
    cases, hashes, prior = reviewed_cases()
    by_prior = {(row['image_id'], row['reference_ids']['fruit']): row for row in prior['reviewed']}
    segmenter = Segmenters('0')
    (stage/'gallery').mkdir()
    rows = []
    for image, links in cases:
        rgb, reviewed = read_reference(image, reviewed=True)
        full = (0, 0, rgb.shape[1], rgb.shape[0])
        for link in links:
            bbox = bounds(reviewed['fruit'][link['fruit']])
            fixed = tuple(research_roi(bbox, *full[2:]))
            cropped = clip(reviewed, fixed)
            reference = reviewed['pedicel'][link['pedicel']]
            skeleton = thin(reference)
            if not rows:
                for _ in range(3):
                    segmenter.predict('a_roi', rgb, fixed)
                    segmenter.predict('a_full', rgb, full)
            question = dict(id=f"{image['id']}-{link['fruit']}", image_id=image['id'], image_sha256=image['image_sha256'],
                            target_xyxy=bbox, link=link, fixed_roi=fixed, models={}, reviewed_masks={})
            old = by_prior[(image['id'], link['fruit'])]
            for mode, source in (('full', reviewed), ('fixed_roi', cropped)):
                for dialect, trace_engine in (('v62', trace_pedicel), ('v63', trace_v63)):
                    trace = trace_engine(bbox, source)
                    if dialect == 'v62':
                        model = 'a_full' if mode == 'full' else 'a_roi'
                        receipt = old['models'][model]['reference']
                        if (trace['status'], trace.get('pedicel_id'), trace['reason_codes']) != (
                                receipt['status'], receipt['selected'], receipt['reasons']):
                            raise ValueError('V6.2 geometry baseline differs from the published receipt')
                    question['reviewed_masks'][mode+'_'+dialect] = dict(
                        outcome=matching(trace, link['pedicel']), trace=trace,
                        skeleton_coverage_2px=coverage(trace.get('centerline_xy', []), skeleton))
            baseline = question['reviewed_masks']['full_v62']['trace']
            new = question['reviewed_masks']['full_v63']['trace']
            factors = set(baseline['reason_codes']+new['reason_codes'])
            if visible_fraction(reference, fixed) < 1:
                factors.add('FIXED_ROI_TRUNCATES_ANNOTATED_PEDICEL')
            if new['status'] == 'TRACED_2D' and baseline['status'] != 'TRACED_2D':
                factors.add('V62_RULE_TOO_RESTRICTIVE_ON_THIS_REFERENCE')
            if new['status'] == 'NEEDS_REOBSERVATION':
                factors.add('REFERENCE_ROUTE_REQUIRES_REVIEW')
            question['failure_factors'] = sorted(factors)
            images = [panel(rgb, fixed, bbox, reference, new, 'Reviewed masks / V6.3',
                            question['reviewed_masks']['full_v63']['outcome'])]
            for mode in VARIANTS:
                (trace, masks, window, adaptive), timing = timed(
                    torch, lambda: predicted(mode, segmenter, rgb, bbox, fixed, full))
                metrics = prediction_score(trace, masks, reference, skeleton, reviewed['pedicel'], link)
                roi_window = adaptive['final_roi'] if mode != 'a_full' else None
                selected = masks.get('pedicel', {}).get(trace.get('pedicel_id'))
                if selected is None and masks.get('pedicel'):
                    scores = strongest(reference, masks['pedicel'])
                    selected = masks['pedicel'].get(scores['best_id'])
                images.append(panel(rgb, window, bbox, selected, trace, mode, metrics['outcome']+' '+(
                    trace['reason_codes'][0] if trace['reason_codes'] else '')))
                question['models'][mode] = dict(metrics, trace=trace, adaptive=adaptive, runtime=timing,
                                                reference_visible_fraction=visible_fraction(reference, window),
                                                reference_roi_visible_fraction=visible_fraction(reference, roi_window)
                                                if roi_window else None)
            if not cv2.imwrite(str(stage/'gallery'/f"{question['id']}.jpg"), np.concatenate(images, axis=1)):
                raise OSError('Cannot write development gallery')
            rows.append(question)
    reviewed_stats = {key: dict(Counter(row['reviewed_masks'][key]['outcome'] for row in rows))
                      for key in rows[0]['reviewed_masks']}
    result = dict(status='PASS', date='2026-12-11', study='OPERATOR_REVIEWED_DEVELOPMENT_ONLY',
                  input_sha256=hashes, device=torch.cuda.get_device_name(),
                  algorithm_sha256=sha256(V6/'adaptive_v63.py'),
                  checkpoints={key: spec.metadata() for key, spec in CHECKPOINTS.items()},
                  independent=dict(status='NOT_EVALUATED', frozen_members=24), locked_test='UNOPENED_FOR_V63',
                  reference_limit='Reviewed links are development references. Anchor box is simulated from reviewed fruit.',
                  reviewed_mask_summary=reviewed_stats, metrics=summarize(rows), rows=rows, **FLAGS)
    write_json(stage/'evaluation.json', result)
    write_gallery(stage, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('RTX CUDA evidence requires a CUDA-enabled Python')
    target, stage = safe_directory(args.output.parent, args.output.name)
    run(stage, torch)
    print(publish(stage, target))
