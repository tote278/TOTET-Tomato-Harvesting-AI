"""Restricted, append-only persistence for explicit focused geometry decisions."""
from __future__ import annotations
import json
import math
import re
from datetime import datetime,timezone
from pathlib import Path
from uuid import UUID,uuid4
from wur_dataset import HARVEST,WORKSPACE,load_json,sha256,WurError
from prepare_wur_geometry_focus import DEFAULT_FOCUS

SCHEMA='wur_geometry_keypoint_reviews_v1'
VERDICTS={'GT_CORRECT','GT_INCORRECT','AMBIGUOUS','UNCLEAR'}


def leading_identity(text):
    image=re.match(r'^\s*image[_\s:#=-]*(\d+)\b',text,re.I)
    if image:
        ann=re.match(r'^\s*(?:[/,;|:-]\s*)?(?:annotation|ann)[_\s:#=-]*(\d+)\b',text[image.end():],re.I)
        return {'image_id':int(image[1]),'annotation_id':int(ann[1]) if ann else None}
    ann=re.match(r'^\s*(?:annotation|ann)[_\s:#=-]*(\d+)\b',text,re.I)
    return {'image_id':None,'annotation_id':int(ann[1])} if ann else None


def evidence_identity_warnings(record):
    warnings=[];target=record['target']
    for field in ('notes','evidence'):
        identity=leading_identity(record[field])
        if identity and (identity['image_id'] is not None and identity['image_id']!=target['source_image_id'] or
                identity['annotation_id'] is not None and identity['annotation_id']!=target['source_annotation_id']):
            warnings.append({'code':'EVIDENCE_TARGET_IDENTITY_MISMATCH','field':field,'claimed_identity':identity,
                'target_image_id':target['source_image_id'],'target_annotation_id':target['source_annotation_id']})
    return warnings


def timestamp(value):
    if not isinstance(value,str):raise WurError('timestamp text required')
    parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
    if parsed.tzinfo is None:raise WurError('timezone-aware timestamp required')
    return parsed


def validate_envelope(value,manifest):
    if not isinstance(value,dict):raise WurError('geometry review object required')
    if value.get('schema')!=SCHEMA:raise WurError('geometry review schema required')
    for name in ('bundle_fingerprint','dataset_manifest_sha256','source_coco_sha256'):
        if value.get(name)!=manifest[name]:raise WurError(f'geometry provenance mismatch: {name}')
    if value.get('coverage_complete') is not False or value.get('sample_review_status')!='UNCHANGED' or value.get('READY_FOR_CUT') is not False:
        raise WurError('geometry reviews cannot approve coverage, samples or cutting')
    UUID(value['export_id']);timestamp(value['exported_utc'])
    records=value.get('decisions')
    if not isinstance(records,list) or not 1<=len(records)<=2000:raise WurError('expected1..2000 explicit decisions')
    cases={c['case_id']:c for c in manifest['cases']};ids=set()
    for record in records:
        if not isinstance(record,dict):raise WurError('decision object required')
        UUID(record['review_id']);timestamp(record['reviewed_utc'])
        if record['review_id'] in ids:raise WurError('duplicate review event ID')
        ids.add(record['review_id']);case=cases.get(record.get('case_id'))
        if case is None or record.get('case_sha256')!=case['case_sha256']:raise WurError('case fingerprint mismatch')
        if case['source_annotation_id'] is None:raise WurError('no GT annotation for this prediction')
        if record.get('verdict') not in VERDICTS:raise WurError('unsupported geometry verdict')
        target=record['target']
        if not isinstance(target,dict):raise WurError('geometry target object required')
        expected={'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],'task':case['task'],
            'source_image_id':case['source_image_id'],'source_annotation_id':case['source_annotation_id']}
        if any(target.get(k)!=v for k,v in expected.items()):raise WurError('target identity mismatch')
        if target.get('scope')=='keypoint':
            index=target.get('keypoint_index')
            if type(index) is not int or not 0<=index<6 or case['keypoint_names'][index]!=target.get('keypoint_name'):raise WurError('point name/order mismatch')
        elif target.get('scope')=='annotation':
            index=None
            if target.get('keypoint_index') is not None or target.get('keypoint_name') is not None:raise WurError('annotation scope mismatch')
        else:raise WurError('invalid geometry review scope')
        for key in ('reviewer','notes','evidence'):
            if not isinstance(record.get(key),str) or not record[key].strip() or len(record[key])>12000:raise WurError(f'explicit {key} required')
        if record.get('manual_inspection') is not True:raise WurError('manual inspection attestation required')
        seen=record.get('observed_views',[])
        if not isinstance(seen,list) or 'source' not in seen or case['gt_roi'] and 'gt_roi' not in seen:raise WurError('source and available GT ROI must be loaded/inspected')
        if record.get('coverage_complete') is not False or record.get('annotations_verified') is not False or record.get('sample_review_status')!='UNCHANGED' or record.get('READY_FOR_CUT') is not False:
            raise WurError('geometry decision cannot imply sample approval')
        kind=record.get('prediction_kind')
        if kind not in ('oracle','e2e'):raise WurError('prediction provenance required')
        # Coordinates are immutable evidence snapshots, never editable replacements for labels.
        values=case['gt_annotation']['keypoints'];snap=record['coordinate_snapshot']
        if not isinstance(snap,dict):raise WurError('coordinate snapshot object required')
        if index is not None:
            v=values[index*3+2];gt=values[index*3:index*3+2] if v in (1,2) else None
            region=case['oracle_region'] if kind=='oracle' else case['predicted_region']
            selected=None if not region or region['selected_index'] is None else region['candidates'][region['selected_index']]
            point=None if selected is None else selected['keypoints'][index]
            pred=None if point is None else point['xy_source_px'];confidence=None if point is None else point['confidence']
            error=math.dist(gt,pred) if gt is not None and pred is not None else None
            if snap.get('index')!=index or snap.get('name')!=case['keypoint_names'][index] or snap.get('gt')!=gt or snap.get('prediction')!=pred or snap.get('visibility')!=v or snap.get('confidence')!=confidence:
                raise WurError('coordinate/visibility/confidence snapshot differs from frozen evidence')
            if (error is None)!=(snap.get('error_px') is None) or error is not None and abs(error-snap['error_px'])>1e-7:raise WurError('pixel-error snapshot differs')
        elif snap!={'index':None,'name':'annotation','gt':None,'prediction':None,'visibility':None,'confidence':None,'error_px':None}:
            raise WurError('annotation scope cannot claim individual coordinates')
    return value


class GeometryReviewStore:
    def __init__(self,manifest_path=DEFAULT_FOCUS/'manifest.json',directory=HARVEST/'reviews/wur_geometry_decisions'):
        self.manifest_path=Path(manifest_path).resolve();self.directory=Path(directory).resolve()
        forbidden=[HARVEST/'datasets',HARVEST/'models',*[WORKSPACE/name for name in ('datasets','runs','laboro_little','hailo_export')]]
        if any(self.directory.is_relative_to(p.resolve()) for p in forbidden):raise WurError('review output cannot enter protected data/models')

    def save(self,value):
        manifest=load_json(self.manifest_path);validate_envelope(value,manifest)
        # New saves reject explicit foreign identities. Historical validation/import stays lossless.
        for record in value['decisions']:
            if evidence_identity_warnings(record):raise WurError('Evidence target identity mismatch: notes/evidence start with another image/annotation')
        # Serialize before file creation: malformed/nonfinite imports cannot leave partial reviews.
        encoded=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        self.directory.mkdir(parents=True,exist_ok=True)
        path=self.directory/f'geometry-review-v1-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}.json'
        # Exclusive creation: no current/last file, no source overwrite and no caller-controlled filename.
        with path.open('x',encoding='utf-8') as stream:stream.write(encoded)
        return {'status':'SAVED','filename':path.name,'path':str(path),'sha256':sha256(path),
            'decision_count':len(value['decisions']),'coverage_complete':False,'sample_review_status':'UNCHANGED','READY_FOR_CUT':False}
