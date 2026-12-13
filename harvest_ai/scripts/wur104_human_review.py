"""Build a read-only human-review bundle from saved WUR104 evidence. No inference."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / 'harvest_ai/reports/WUR-FP32-104-20261101-073545-f8967b'
DATASET = ROOT / 'harvest_ai/datasets/normalized/wur_structural'
NAMES = ['tomato', 'main_stem', 'peduncle', 'petiole']
STRUCTURAL = {2, 3}
SYSTEMS = ('FP32_PT_A', 'HEF_A', 'FP32_PT_B', 'HEF_B')
NEAR_IOU_BAND = (.45, .55)  # Review display only; never used for matching.
STATES = dict(INT8_ACCURACY_ACCEPTANCE='UNKNOWN', ANNOTATION_CORRECTNESS='UNKNOWN',
              SCENE_INDEPENDENCE='UNKNOWN', BIOLOGICAL_KEYPOINT_SEMANTICS='UNKNOWN',
              GT_COVERAGE='UNKNOWN_PENDING_REVIEW', READY_FOR_CUT=False)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def reserve_output(output):
    Path(output).mkdir(parents=True, exist_ok=False)


def optional_number(value, cast=float):
    return None if value is None or value == '' else cast(value)


def json_field(value):
    """Historical artifact manifests retain some CSV JSON cells as strings."""
    return json.loads(value) if isinstance(value, str) else value


def overlap(a, b):
    """Geometric overlap for inspection only, not a new matching procedure."""
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.0


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def prediction_index(rows):
    indexed = {}
    for row in rows:
        if row['system'] not in SYSTEMS:
            continue
        key = row['system'], int(row['image_id']), int(row['prediction_index'])
        if key in indexed:
            raise ValueError(f'Duplicate prediction identity: {key}')
        indexed[key] = dict(system=key[0], image_id=key[1], prediction_index=key[2],
                            class_id=NAMES.index(row['class_name']), class_name=row['class_name'],
                            confidence=float(row['score']), bbox_xyxy_source_px=json.loads(row['bbox_xyxy_source_px']),
                            saved_assignment=row['assignment'],
                            published_annotation_reference_id=optional_number(row['annotation_id'], int),
                            saved_IoU=optional_number(row['IoU']))
    return indexed


def point_evidence(row, predictions):
    point = row['comparison'][-1]; image_id = int(row['image_id']); class_id = int(row['class_id'])
    target = xyxy(json.loads(row['GT_bbox_xywh']))
    result = dict(saved_transition=row['transition'], saved_failure_observation=row['failure_observation'])
    for role, backend, prefix in [('FP32', 'FP32_PT', 'reference'), ('HEF', 'HEF', 'candidate')]:
        system = f'{backend}_{point}'
        index = optional_number(row[f'{prefix}_prediction_index'], int)
        matched = predictions.get((system, image_id, index)) if index is not None else None
        if index is not None and (matched is None or matched['class_id'] != class_id or
                                  matched['saved_assignment'] != 'TP' or
                                  matched['published_annotation_reference_id'] != int(row['annotation_id'])):
            raise ValueError('Saved GT assignment does not bind to exact prediction')
        candidates = [p for (s, i, _), p in predictions.items()
                      if s == system and i == image_id and p['class_id'] == class_id]
        best = max(candidates, key=lambda p: overlap(p['bbox_xyxy_source_px'], target), default=None)
        result[role] = dict(system=system, matched_prediction_index=index, matched_prediction=copy.deepcopy(matched),
                            saved_matched_IoU=optional_number(row[f'{prefix}_IoU']),
                            saved_best_retained_IoU=optional_number(row[f'{prefix}_best_retained_IoU']),
                            best_same_class=None if best is None else dict(copy.deepcopy(best),
                                iou_to_target=overlap(best['bbox_xyxy_source_px'], target),
                                relation='GEOMETRIC_NEAREST_ONLY_NOT_GT_ASSIGNMENT_OR_PHYSICAL_IDENTITY'))
    return result


def is_near(value):
    return value is not None and NEAR_IOU_BAND[0] <= value <= NEAR_IOU_BAND[1]


def priority(case):
    if case['image_id'] == 632:
        group = 0
    elif case['case_type'] == 'NO_PUBLISHED_STRUCTURAL_GT':
        group = 1
    elif (case['image_id'], case['annotation_id']) in [(124, 21911), (261, 21679), (680, 21804)]:
        group = 2
    elif case.get('transition_B') == 'REFERENCE_ONLY_MATCH':
        group = 3
    elif case.get('transition_B') == 'CANDIDATE_ONLY_MATCH':
        group = 4
    elif 'BBOX_LOCALIZATION_BOUNDARY' in case['tags'] or 'NEAR_IOU_050' in case['tags']:
        group = 5
    elif case.get('transition_B') == 'BOTH_MISS':
        group = 6
    elif case['case_type'] == 'COVERAGE_CANDIDATE_RECORD':
        group = 7
    else:
        group = 8
    return group, case['image_id'], case['case_type'] != 'NO_PUBLISHED_STRUCTURAL_GT', case['case_id']


def make_cases(transitions, prediction_rows, coverage_candidates, images):
    predictions = prediction_index(prediction_rows)
    grouped = {}
    for row in transitions:
        if row['comparison'] not in ('HEF_VS_FP32_A', 'HEF_VS_FP32_B') or int(row['class_id']) not in STRUCTURAL:
            continue
        key = int(row['image_id']), int(row['annotation_id'])
        point = row['comparison'][-1]
        if point in grouped.setdefault(key, {}):
            raise ValueError('Duplicate GT transition identity')
        grouped[key][point] = row
    cases = []
    for (image_id, ann_id), points in grouped.items():
        row = points.get('B') or points['A']
        evidence = {p: point_evidence(r, predictions) for p, r in points.items()}
        tags = [row['transition']]
        if row['transition'] in ('REFERENCE_ONLY_MATCH', 'CANDIDATE_ONLY_MATCH'):
            tags.append('FP32_HEF_DISAGREEMENT')
        for ev in evidence.values():
            if ev['saved_failure_observation'] == 'RETAINED_PAIRED_BOX_CROSSES_GT_IOU_BOUNDARY':
                tags.append('BBOX_LOCALIZATION_BOUNDARY')
            if any(is_near(ev[role][key]) for role in ('FP32', 'HEF')
                   for key in ('saved_matched_IoU', 'saved_best_retained_IoU')):
                tags.append('NEAR_IOU_050')
        cases.append(dict(case_id=f'gt:image{image_id}:ann{ann_id}', case_type='PUBLISHED_STRUCTURAL_GT',
                          image_id=image_id, annotation_id=ann_id, class_id=int(row['class_id']),
                          class_name=row['class_name'], task='detect', GT_bbox_xywh=json.loads(row['GT_bbox_xywh']),
                          transition_B=points.get('B', {}).get('transition'), points=evidence, tags=sorted(set(tags))))
    for image_id, image in images.items():
        if not any(ann['class_id'] in STRUCTURAL for ann in image['gt']):
            cases.append(dict(case_id=f'image:image{image_id}:no-structural-gt', case_type='NO_PUBLISHED_STRUCTURAL_GT',
                              image_id=image_id, annotation_id=None, class_id=None, class_name='structural',
                              task='detect', GT_bbox_xywh=None, tags=['NO_PUBLISHED_STRUCTURAL_GT', 'COVERAGE_UNKNOWN'],
                              points={}))
    seen = set()
    for candidate in coverage_candidates:
        key = candidate['system'], int(candidate['image_id']), int(candidate['prediction_index'])
        pred = predictions.get(key)
        if pred is None or pred['confidence'] != candidate['score'] or pred['bbox_xyxy_source_px'] != candidate['bbox_xyxy_source_px'] or pred['class_id'] != candidate['class_id'] or pred['saved_assignment'] != 'FP_RELATIVE_TO_PUBLISHED_GT':
            raise ValueError(f'Candidate does not bind to exact unmatched prediction: {key}')
        if key in seen:
            raise ValueError('Duplicate coverage candidate identity')
        seen.add(key)
        tags = ['COVERAGE_UNKNOWN', 'UNMATCHED_PREDICTION_RECORD']
        if is_near(candidate['max_iou']): tags.append('NEAR_IOU_050')
        cases.append(dict(case_id=f'coverage:{key[0]}:image{key[1]}:prediction{key[2]}',
                          case_type='COVERAGE_CANDIDATE_RECORD', image_id=key[1],
                          annotation_id=candidate['annotation_id'],
                          annotation_reference_kind='NEAREST_PUBLISHED_GT_ONLY_NOT_ASSIGNED',
                          class_id=candidate['class_id'], class_name=candidate['class_name'], task='detect',
                          GT_bbox_xywh=None, points={}, tags=tags, coverage_candidate=copy.deepcopy(candidate),
                          focus_bbox_xyxy=pred['bbox_xyxy_source_px']))
    cases.sort(key=priority)
    for rank, case in enumerate(cases, 1):
        case.update(priority_rank=rank, status='PENDING_REVIEW', physical_visibility='UNKNOWN_REQUIRES_REVIEW',
                    quantization_only_cause='UNKNOWN', annotation_correctness='UNKNOWN', READY_FOR_CUT=False)
    return cases


def require_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'SHA mismatch: {path}: expected {expected}, got {actual}')


def prepare(run):
    """Verify historical evidence and load only cohort-linked annotations/predictions."""
    seal = load(run / 'handoff_seal.json')
    require_hash(run / 'result_file_hashes_closed.json', seal['closed_file_hash_map_sha256'])
    closed = load(run / 'result_file_hashes_closed.json')['files']
    for relative, expected in closed.items():
        require_hash(run / relative, expected)
    protocol = load(run / 'protocol.json')
    require_hash(run / 'protocol.json', load(run / 'final_receipt.json')['protocol_sha256'])
    for relative, expected in protocol['bindings'].items():
        require_hash(ROOT / relative, expected)
    manifest = load(DATASET / 'manifest.json')
    coco_path = Path(manifest['source_root']) / 'annotations.json'
    require_hash(coco_path, manifest['source_coco_sha256'])
    published = {a['id']: a for a in load(coco_path)['annotations']}
    samples = {s['source_image_id']: s for s in manifest['samples'] if s['task'] == 'detect'}
    members = load(run / 'artifact_manifest.json')['members']
    if len(members) != 104 or len({m['image_id'] for m in members}) != 104:
        raise ValueError('Frozen cohort must have 104 unique members')
    if {m['image_id'] for m in members} != {m['image_id'] for m in protocol['members']}:
        raise ValueError('Cohort membership differs from frozen protocol')
    images = {}
    from PIL import Image, ImageOps
    for member in members:
        image_id = member['image_id']; sample = samples[image_id]
        source = DATASET / member['source_image']
        require_hash(source, member['source_image_sha256'])
        if sample['split'] != 'val' or sample['source_annotation_ids'] != json_field(member['source_annotation_ids']):
            raise ValueError(f'Frozen source annotation/split identity differs: image{image_id}, '
                             f'split={sample["split"]}, sample IDs={sample["source_annotation_ids"]}, '
                             f'frozen IDs={member["source_annotation_ids"]}')
        with Image.open(source) as original:
            oriented = ImageOps.exif_transpose(original)
            if list(oriented.size) != [sample['source_width'], sample['source_height']]:
                raise ValueError('EXIF-oriented source dimensions differ')
        gt = sample['source_annotations']
        for ann in gt:
            raw = published[ann['id']]
            if raw['image_id'] != image_id or raw['bbox'] != ann['source_bbox']:
                raise ValueError('GT bbox/source identity differs from published COCO')
        images[image_id] = dict(image_id=image_id, gt=gt, width=sample['source_width'], height=sample['source_height'],
                                source_path=str(source), source_sha256=member['source_image_sha256'],
                                source_annotation_ids=json_field(member['source_annotation_ids']),
                                group_proxy=sample['group_id'], group_independence='UNKNOWN', binding=member)
    transitions = read_csv(run / 'paired_GT_transitions.csv')
    for row in transitions:
        if row['comparison'] not in ('HEF_VS_FP32_A', 'HEF_VS_FP32_B'): continue
        image_id = int(row['image_id']); ann_id = int(row['annotation_id'])
        effective = next(a for a in images[image_id]['gt'] if a['id'] == ann_id)
        raw = published[ann_id]
        if raw['image_id'] != image_id or effective['bbox'] != json.loads(row['GT_bbox_xywh']):
            raise ValueError('Saved transition GT differs from publisher')
    predictions = read_csv(run / 'per_prediction.csv')
    coverage = load(run / 'coverage_review_candidates.json')
    if coverage['candidate_count'] != len(coverage['records']) or len(coverage['records']) != 196:
        raise ValueError('Expected 196 coverage candidate records')
    provenance = dict(schema='wur104_human_review_provenance_v1', source_run=run.name,
                       source_run_path=str(run.relative_to(ROOT)), source_closed_hash_map_sha256=sha(run / 'result_file_hashes_closed.json'),
                       source_artifacts={name: sha(run / name) for name in ['paired_GT_transitions.csv', 'per_image_per_class.csv',
                           'per_prediction.csv', 'coverage_review_candidates.csv', 'coverage_review_candidates.json',
                           'paired_comparisons.json', 'artifact_manifest.json', 'protocol.json', 'gallery/index.html']},
                       dataset_manifest_sha256=sha(DATASET / 'manifest.json'), source_coco_sha256=manifest['source_coco_sha256'],
                       source_commit=manifest['source_commit'], original_protocol_sha256=protocol['original_protocol_sha256'],
                       models={k: protocol[k + '_sha256'] for k in ('pt', 'onnx', 'hef')},
                       model_files={k: protocol.get(k + '_file') for k in ('pt', 'onnx')},
                       operating_points=protocol['operating_points'], nms_iou=protocol['nms_iou'], matching=protocol['matching'],
                       bbox_policy='Unchanged saved derivative clipping; published source_bbox retained separately',
                       verified_closed_files=len(closed), verified_protocol_bindings=len(protocol['bindings']),
                       no_new_inference=True, **STATES)
    return transitions, predictions, coverage['records'], images, provenance


def build(run, output):
    if output.exists():
        raise FileExistsError(f'Review output already exists: {output}')
    transitions, predictions, coverage, images, provenance = prepare(run)
    cases = make_cases(transitions, predictions, coverage, images)
    counts = Counter(c['transition_B'] for c in cases if c['case_type'] == 'PUBLISHED_STRUCTURAL_GT')
    if counts != Counter(BOTH_MISS=158, REFERENCE_ONLY_MATCH=33, CANDIDATE_ONLY_MATCH=1, BOTH_MATCH=88):
        raise ValueError(f'Unexpected B structural transitions: {counts}')
    types = Counter(c['case_type'] for c in cases)
    if types != Counter(PUBLISHED_STRUCTURAL_GT=280, NO_PUBLISHED_STRUCTURAL_GT=15, COVERAGE_CANDIDATE_RECORD=196):
        raise ValueError(f'Unexpected case types: {types}')
    reserve_output(output)
    (output / 'rgb').mkdir(); (output / 'thumbnails').mkdir()
    from PIL import Image, ImageOps
    # Existing WUR renderer and focused-reviewer navigation, without modifying either.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wur_priority import overlay
    pred_index = prediction_index(predictions)
    for image_id, image in images.items():
        with Image.open(image['source_path']) as source:
            rgb = ImageOps.exif_transpose(source).convert('RGB')
            rgb.save(output / 'rgb' / f'image{image_id}.png')
            overlay(rgb, [dict(class_id=a['class_id'], bbox=a['bbox']) for a in image['gt'] if a['class_id'] in STRUCTURAL],
                    (480, 270)).save(output / 'thumbnails' / f'image{image_id}.jpg', quality=90)
        image['rgb_url'] = f'rgb/image{image_id}.png'
        image['rgb_sha256'] = sha(output / image['rgb_url'])
        image['predictions'] = {system: [p for (s, i, _), p in pred_index.items()
                                        if s == system and i == image_id and p['class_id'] in STRUCTURAL] for system in SYSTEMS}
        image['gt'] = [a for a in image['gt'] if a['class_id'] in STRUCTURAL]
    provenance['implementation_files'] = {p.name: sha(p) for p in [Path(__file__),
        Path(__file__).with_name('wur104_human_review.js'), Path(__file__).with_name('wur104_human_review.html'),
        Path(__file__).with_name('wur_geometry_review_tools.js'), Path(__file__).with_name('wur_priority.py')]}
    provenance_sha = canonical_sha(provenance)
    for case in cases:
        binding = images[case['image_id']]['binding']
        case['provenance'] = dict(provenance_sha256=provenance_sha, source_sha256=binding['source_image_sha256'],
                                  input_sha256=binding['input_sha256'], label_sha256=binding['label_sha256'],
                                  FP32_raw_sha256=binding['FP32_raw_sha256'], HEF_A_raw_sha256=binding['HEF_A_raw_sha256'],
                                  HEF_B_raw_sha256=binding['HEF_B_raw_sha256'], models=provenance['models'],
                                  source_artifacts=provenance['source_artifacts'])
        case['case_sha256'] = canonical_sha(case)
    summary = dict(status='PASS_REVIEW_PREPARATION_ONLY', case_count=len(cases), images=104,
                    case_types=dict(types), structural_transitions_B=dict(counts),
                    near_IoU_band_display_only=list(NEAR_IOU_BAND),
                    near_IoU_tagged_cases=sum('NEAR_IOU_050' in c['tags'] for c in cases),
                    no_structural_gt_image_ids=[i for i, image in images.items() if not image['gt']],
                    boundary_cases=[c['case_id'] for c in cases if 'BBOX_LOCALIZATION_BOUNDARY' in c['tags']],
                    case_status='PENDING_REVIEW', human_verdicts_created=0,
                    counts_are='Review records at overlapping scopes, NOT physical object counts or error prevalence', **STATES)
    queue = dict(schema='wur104_human_review_queue_v1', created_utc=datetime.now(timezone.utc).isoformat(),
                  summary=summary, provenance=provenance, provenance_sha256=provenance_sha, cases=cases,
                  images={str(k): v for k, v in images.items()})
    write_json(output / 'review_queue.json', queue)
    write_json(output / 'provenance.json', provenance)
    write_json(output / 'summary.json', summary)
    with (output / 'review_queue.csv').open('x', encoding='utf-8', newline='') as stream:
        fields = ['priority_rank', 'case_id', 'case_type', 'image_id', 'annotation_id', 'class_name', 'task',
                  'status', 'transition_B', 'tags', 'case_sha256', 'provenance', 'points', 'coverage_candidate']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore'); writer.writeheader()
        for case in cases:
            writer.writerow({k: json.dumps(case[k], ensure_ascii=False) if isinstance(case.get(k), (list, dict))
                             else case.get(k) for k in fields})
    script_dir = Path(__file__).parent
    for src, name in [('wur_geometry_review_tools.js', 'reviewer_geometry_tools.js'),
                      ('wur104_human_review.js', 'review.js')]:
        with (output / name).open('xb') as stream: stream.write((script_dir / src).read_bytes())
    data = json.dumps(queue, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    template = (script_dir / 'wur104_human_review.html').read_text(encoding='utf-8')
    with (output / 'index.html').open('x', encoding='utf-8') as stream:
        stream.write(template.replace('/* REVIEW_QUEUE_DATA */', data))
    write_json(output / 'bundle_hashes.json', dict(schema='wur104_review_bundle_hashes_v1',
        files={p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}, **STATES))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source_run.resolve(), args.output.resolve()), indent=2))


if __name__ == '__main__':
    main()
