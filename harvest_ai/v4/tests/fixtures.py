"""Deliberately synthetic pixels/observations, never camera evidence or real GT."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageDraw

from harvest_ai.v4.catalog import Catalog, PROTOCOL, write_json, digest


def catalog(root):
    root = Path(root); root.mkdir(exist_ok=True, parents=True)
    frames = []
    for i in range(1, 6):
        path = root / f'SYNTHETIC-view-{i}.png'
        image = Image.new('RGB', (160, 120), (20 * i, 30, 40))
        draw = ImageDraw.Draw(image)
        draw.ellipse((40, 45, 80, 105), fill=(190, 50, 40))
        draw.line([(60, 45), (60, 25), (40, 10)], fill='green', width=3)
        draw.line([(60, 25), (90, 10)], fill='green', width=3)
        draw.text((2, 2), 'SYNTHETIC ONLY', fill='white'); image.save(path)
        frames.append(dict(frame_id=f'F{i}', view_id=f'V{i}', captured_utc=f'2026-11-08T00:00:0{i}Z',
            width=160, height=120, source=dict(path=path.name, sha256=digest(path), bytes=path.stat().st_size,
            source_ref='SYNTHETIC_TEST_ONLY', source_split='UNASSIGNED', current_split='UNASSIGNED',
            historical_splits=[], license='SYNTHETIC_NOT_A_DATASET', group_id='SYNTHETIC-GROUP'),
            predictions=[dict(prediction_id='SYNTHETIC-prediction-1',candidate_id='SYNTHETIC-candidate-1',
                bbox=[40,45,80,105],class_name='l_fully_ripened',confidence=.999,model_sha256='1'*64)] if i==1 else []))
    value = dict(schema='totet.v4.fruit_first_catalog_v1', data_kind='SYNTHETIC_TEST',
        protocol_sha256=digest(PROTOCOL), parent_v2=None, frames=frames)
    write_json(root/'catalog.json', value)
    return Catalog(root/'catalog.json', allow_synthetic=True)


def event(cat, index=1, episode=None, previous=None):
    f = cat.frames[f'F{index}']
    return dict(schema='totet.v4.pair_observation_v1', event_id=str(uuid4()),
        reviewed_utc='2026-11-08T01:00:00Z', reviewer='SYNTHETIC QA ONLY',
        review_episode_id=episode or str(uuid4()), catalog_sha256=cat.sha256,
        protocol_sha256=cat.value['protocol_sha256'], frame_id=f['frame_id'],
        source_sha256=f['source']['sha256'], fruit_id='P001-F01', pedicel_id='P001-IP01',
        prediction_id=None, fruit_bbox=[40, 45, 80, 105],
        identity='SAME_TARGET', previous_event_id=previous,
        identity_evidence='SYNTHETIC identity assertion only; not real physical verification',
        ripeness='FULLY_RIPE_OBSERVED', morphology='ELONGATED_OBSERVED',
        fruit_evidence='SYNTHETIC observed contour and maturity description, not GT',
        attachment=dict(status='VISIBLE', xy=[60, 45], evidence='SYNTHETIC visible interface'),
        pedicel=dict(part_type='individual_pedicel', visibility='VISIBLE',
            segments=[[[60, 45], [60, 25]]], evidence='SYNTHETIC continuous visible segment'),
        association='OBSERVED_CONTINUOUS', association_evidence='SYNTHETIC direct visible route',
        difficulties=[], notes='SYNTHETIC notes', evidence='SYNTHETIC source pixels only',
        manual_inspection=True, single_fruit_attestation=True, review_status='REVIEWED', supersedes=None,
        annotation_status='PROTOCOL_PENDING', gt_status='UNVERIFIED',
        execution_authorized=False, READY_FOR_CUT=False)


def changed(value, **updates):
    result=deepcopy(value); result.update(updates); return result
