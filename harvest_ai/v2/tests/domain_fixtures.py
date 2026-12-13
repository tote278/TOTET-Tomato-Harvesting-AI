"""Temporary SYNTHETIC domain-review inputs; never real review events."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from PIL import Image


def manifest(root):
    root=Path(root);(root/'images').mkdir(parents=True)
    cases=[]
    for n in range(1,4):
        path=root/'images'/f'SYNTHETIC-{n}.png';Image.new('RGB',(120,80),(n*40,50,70)).save(path)
        cases.append(dict(case_id=f'SYN-{n:03d}',source_id='SYNTHETIC',source_path=f'images/{path.name}',
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_split='train',oriented_dimensions=[120,80],
            source_image_id=None,existing_derivative_memberships=[],historical_derivative_memberships=[{'split':'val'}] if n==3 else [],
            purpose='MORPHOLOGY_CANDIDATE',attribution=dict(title='SYNTHETIC QA',creator='TEST ONLY',license='TEST ONLY',url='https://example.invalid'),
            ai_visual_triage_note='SYNTHETIC: this caption must never prefill a verdict',human_review_status='PENDING_REVIEW'))
    value=dict(schema='totet.v2.elongated_candidate_gallery_v1',synthetic_fixture=True,case_count=3,cases=cases,
               PROTOCOL_PENDING=True,READY_FOR_CUT=False)
    path=root/'candidates.json';path.write_text(json.dumps(value),encoding='utf-8');return path


def event(store,case='SYN-001',scope='FRUIT',**updates):
    from harvest_ai.v2 import domain_review as api
    context=store.catalog.context(case)
    value=dict(schema=api.EVENT_SCHEMA,event_id=str(uuid4()),reviewer='SYNTHETIC REVIEWER — NOT A REAL VERDICT',
        reviewed_utc='2026-11-02T00:00:00Z',case_id=case,case_sha256=context['case_sha256'],scope=scope,
        target=api.make_target(scope,[10,10,40,60] if scope=='FRUIT' else None,'SYNTHETIC selected object',context['binding']['source_sha256']),
        binding=context['binding'],decision=dict(morphology='UNCLEAR',size_confirmation='UNKNOWN',morphology_evidence='SYNTHETIC QA only',
            size_evidence=None,reference_assessment='UNKNOWN',research_interest='UNKNOWN'),review_status='REVIEWED',
        notes='SYNTHETIC fixture only',evidence='SYNTHETIC pixels; no real biological review',manual_inspection=True,supersedes=None,
        single_fruit_confirmed=scope=='FRUIT',
        training_authorized=False,coverage_approval=False,PROTOCOL_PENDING=True,READY_FOR_CUT=False)
    value.update(updates);return value
