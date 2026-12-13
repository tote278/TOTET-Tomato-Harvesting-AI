"""Build immutable focused-review metadata from existing audit/predictions, no inference."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone
from wur_dataset import HARVEST,WORKSPACE,DEFAULT_OUTPUT,load_json,write_json,sha256,WurError

AUDIT=HARVEST/'reports/wur_geometry_audit_20261031/bundle'
DEFAULT_FOCUS=HARVEST/'reviews/wur_geometry_focus_v1'
PRIORITY=((457,21651),(274,21758),(725,21919),(209,21768))


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def web(path):return '/'+Path(path).resolve().relative_to(WORKSPACE.resolve()).as_posix()


def build(audit=AUDIT,output=DEFAULT_FOCUS):
    audit,output=Path(audit).resolve(),Path(output).resolve()
    if output.exists():raise WurError('refusing existing focused review bundle')
    if not output.is_relative_to((HARVEST/'reviews').resolve()):raise WurError('focus bundle must stay under harvest_ai/reviews')
    manifest=load_json(DEFAULT_OUTPUT/'manifest.json');analyses=load_json(audit/'analyses.json')
    summary=load_json(audit/'summary.json');chosen=summary['recommended_candidate_frozen']
    oracle={(c['source_image_id'],c['source_annotation_id']):c for c in analyses['baseline/gt_roi']['cases']}
    predicted={(c['source_image_id'],c['source_annotation_id']):c for c in analyses[chosen+'/expanded_roi']['cases'] if c['source_annotation_id'] is not None}
    full={s['source_image_id']:s for s in manifest['samples'] if s['task']=='detect' and s['split']=='val'}
    rois={int(s['sample_id'].rsplit('ann',1)[1]):s for s in manifest['samples'] if s['task']!='detect' and s['split']=='val'}
    items=load_json(audit/'review_cases.json')['cases']
    extra=audit/'supplemental/association_review/review_cases.json'
    if extra.exists():items+=load_json(extra)['cases']
    cases=[]
    for item in items:
        key=item['source_image_id'],item['source_annotation_id'];source=full[key[0]]
        gt=item['gt_annotation'];o=oracle.get(key);p=predicted.get(key)
        if gt is None:p=item
        task=item['class_name']+'_pose';pose_sample=rois.get(key[1])
        point='Pd_end' if item['class_name']=='peduncle' else 'Pd'
        case={'case_id':item['case_id'],'source_image_id':key[0],'source_annotation_id':key[1],
            'task':task,'keypoint_names':manifest['taxonomy'][task]['keypoint_names'],
            'skeleton':manifest['taxonomy'][task]['skeleton'],'default_keypoint':point,'split':'val',
            'source':{'url':web(DEFAULT_OUTPUT/source['image_relpath']),'sha256':source['image_sha256'],
                'width':source['width'],'height':source['height'],'source_filename':source['source_filename']},
            'gt_annotation':gt,'neighbors':[a for a in source['source_annotations'] if a['id']!=key[1] and a['class_id'] in (1,2,3)],
            'gt_roi':None if not pose_sample else {'url':web(DEFAULT_OUTPUT/pose_sample['image_relpath']),
                'sha256':pose_sample['image_sha256'],'crop_xyxy_px':pose_sample['crop_xyxy_px'],
                'pixel_origin':pose_sample['crop_xyxy_px'][:2]},
            'predicted_region':p['region'] if p and p['region'] else None,
            'oracle_region':o['region'] if o and o['region'] else None,
            'default_prediction_kind':'oracle' if item['roi_mode']=='gt_roi' else 'e2e',
            'audit_category':item['category'],'priority_reasons':item.get('priority_reasons',[]),
            'audit_case_id':item['case_id'],'audit_source_sha256':sha256(audit/'review_cases.json'),
            'dataset_manifest_sha256':sha256(DEFAULT_OUTPUT/'manifest.json'),
            'source_coco_sha256':manifest['source_coco_sha256'],'READY_FOR_CUT':False}
        case['case_sha256']=digest(case);cases.append(case)
    priority=[]
    for image_id,ann_id in PRIORITY:
        candidates=[c for c in cases if c['source_image_id']==image_id and c['source_annotation_id']==ann_id]
        if not candidates:raise WurError(f'missing priority case {image_id}/{ann_id}')
        # Existing audit deliberately chose oracle for457; expanded predictions for the other3.
        selected=next((c for c in candidates if (c['default_prediction_kind']=='oracle')==(image_id==457)),candidates[0])
        priority.append(selected['case_id'])
    value={'schema':'wur_geometry_focus_manifest_v1','bundle_version':'v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_manifest_sha256':sha256(DEFAULT_OUTPUT/'manifest.json'),'source_coco_sha256':manifest['source_coco_sha256'],
        'audit_report_url':web(HARVEST/'WUR_GEOMETRY_FAILURE_AUDIT.md'),
        'cases':cases,'priority_case_ids':priority,'READY_FOR_CUT':False,
        'review_scope':'annotation/keypoint only; no sample approval, coverage or source label edits'}
    value['bundle_fingerprint']=digest({'schema':value['schema'],'dataset_manifest_sha256':value['dataset_manifest_sha256'],
        'source_coco_sha256':value['source_coco_sha256'],'cases':[(c['case_id'],c['case_sha256']) for c in cases],'priority_case_ids':priority})
    output.mkdir(parents=True);write_json(output/'manifest.json',value)
    write_json(output/'provenance.json',{'manifest_sha256':sha256(output/'manifest.json'),'dataset_unchanged':True,
        'source_audit':str(audit),'source_analysis_sha256':sha256(audit/'analyses.json'),'inference_executed':False,'review_decisions_created':0})
    print(f'PASS focused review metadata: {len(cases)} cases; priority4; {output}')
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,default=AUDIT);p.add_argument('--output',type=Path,default=DEFAULT_FOCUS)
    a=p.parse_args();build(a.audit,a.output)
