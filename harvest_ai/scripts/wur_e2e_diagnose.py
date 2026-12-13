"""Read-only COCO/YOLO visibility audit and offline rescoring of saved predictions."""
from __future__ import annotations
import argparse
import copy
from collections import Counter,defaultdict
from pathlib import Path
from wur_dataset import (HARVEST,DEFAULT_OUTPUT,KEYPOINTS,TASKS,WurError,load_json,write_json,sha256,validate_derivative)
from wur_end_to_end_core import Config
from wur_end_to_end_metrics import evaluate_records
from wur_end_to_end_visuals import write_csv


def visibility_audit(root):
    root=Path(root).resolve();manifest=load_json(root/'manifest.json')
    source=Path(manifest['source_root'])/'annotations.json';raw=load_json(source)
    if sha256(source)!=manifest['source_coco_sha256']:raise WurError('source COCO changed')
    categories={c['id']:c for c in raw['categories']};byid={a['id']:a for a in raw['annotations']}
    splits={s['source_image_id']:s['split'] for s in manifest['samples'] if s['task']=='detect'}
    counts=defaultdict(lambda:[Counter() for _ in range(6)]);exceptions=[];mismatches=[];checked=0
    for ann in raw['annotations']:
        category=categories[ann['category_id']];name=category['name']
        if name not in KEYPOINTS or ann['image_id'] not in splits:continue
        if category['keypoints']!=KEYPOINTS[name]:raise WurError('source schema order mismatch')
        task=name.removeprefix('6kp_')+'_pose';split=splits[ann['image_id']]
        for k,visibility in enumerate(ann['keypoints'][2::3]):counts['source_coco_full',task,split][k][visibility]+=1
        if name=='6kp_petiole' and ann['keypoints'][17]>0:
            exceptions.append({'source_annotation':ann,'split':split,'included_in_pose_derivative':[]})
    for sample in manifest['samples']:
        if sample['task']=='detect':continue
        rows=[list(map(float,line.split())) for line in (root/sample['label_relpath']).read_text().splitlines() if line.strip()]
        if len(rows)!=len(sample['source_annotation_ids']):raise WurError('annotation/label pairing differs')
        left,top,right,bottom=sample['crop_xyxy_px'];w,h=right-left,bottom-top
        for row,aid in zip(rows,sample['source_annotation_ids']):
            ann=byid[aid];checked+=1
            if len(row)!=23:raise WurError('Pose rows must retain six keypoint channels')
            for k,(x,y,v) in enumerate(zip(ann['keypoints'][0::3],ann['keypoints'][1::3],ann['keypoints'][2::3])):
                actual=row[5+3*k:8+3*k];expected=[(x-left)/w,(y-top)/h,v] if v else [0,0,0]
                if any(abs(a-b)>1e-8 for a,b in zip(actual,expected)):
                    mismatches.append({'sample_id':sample['sample_id'],'annotation_id':aid,'keypoint_index':k,'expected':expected,'actual':actual})
                counts['yolo_derivative_rows',sample['task'],sample['split']][k][int(actual[2])]+=1
            for item in exceptions:
                if item['source_annotation']['id']==aid:item['included_in_pose_derivative'].append({'sample_id':sample['sample_id'],
                    'label_path':str(root/sample['label_relpath']),'last_keypoint_triplet':row[-3:]})
    rows=[]
    for (view,task,split),points in sorted(counts.items()):
        names=KEYPOINTS[TASKS[task]['source_category']]
        for k,(name,count) in enumerate(zip(names,points)):
            rows.append({'view':view,'task':task,'split':split,'keypoint_index':k,'keypoint_name':name,
                'total':sum(count.values()),'v0':count[0],'v1':count[1],'v2':count[2],'valid':count[1]+count[2]})
    return {'status':'PASS' if not mismatches else 'FAIL','source_coco_path':str(source),'source_coco_sha256':sha256(source),
        'derivative_manifest_sha256':sha256(root/'manifest.json'),'schema':KEYPOINTS,'visibility_rows':rows,
        'source_to_yolo_rows_checked':checked,'geometry_or_visibility_mismatches':mismatches,
        'petiole_Pd_end_valid_source_exceptions':exceptions,
        'conclusion':'Pd_end is sparsely annotated, not globally absent; preserve the rare valid label; mask only per-instance GT visibility, never reorder or impute',
        'GT_mask_rule':'visibility in {1,2}; v0 contributes no accuracy credit and no confidence requirement',
        'inference_or_training_executed':False}


def load_saved_records(run,root,require_split=None):
    run,root=Path(run).resolve(),Path(root).resolve();doc=load_json(run/'predictions.json');meta=load_json(run/'run.json')
    if meta.get('status')!='COMPLETED':raise WurError('saved run is not completed')
    split=meta.get('evaluation_split')
    if require_split and split!=require_split:raise WurError('wrong saved evaluation split')
    if sha256(root/'manifest.json')!=meta.get('dataset_manifest_sha256'):raise WurError('saved predictions reference a different derivative')
    manifest=load_json(root/'manifest.json');lookup={s['source_image_id']:s for s in manifest['samples'] if s['task']=='detect' and s['split']==split}
    records=copy.deepcopy(doc['images']);ids=[r['source_image_id'] for r in records]
    if len(set(ids))!=len(ids) or set(ids)!=set(meta['source_image_ids']):raise WurError('saved prediction membership mismatch')
    for r in records:
        sample=lookup.get(r['source_image_id'])
        if not sample or r['source_sha256']!=sample['image_sha256']:raise WurError('prediction/source image binding mismatch')
        r['ground_truth']=sample['source_annotations']
    return records,meta


def diagnose(run,root,output):
    run,root,output=Path(run).resolve(),Path(root).resolve(),Path(output).resolve()
    if output.exists():raise WurError('refusing to overwrite diagnosis output')
    protected=[HARVEST/'datasets',HARVEST/'models',HARVEST.parent/'datasets',HARVEST.parent/'runs',HARVEST.parent/'laboro_little']
    if any(output.is_relative_to(p.resolve()) for p in protected):raise WurError('diagnosis output is protected')
    validation=validate_derivative(root)
    if not validation['format_valid']:raise WurError('dataset validation FAIL: '+str(validation['errors'][:4]))
    audit=visibility_audit(root)
    if audit['status']!='PASS':raise WurError('COCO to YOLO visibility/geometry mismatch')
    records,meta=load_saved_records(run,root);config=Config(**meta['parameters']);old=load_json(run/'metrics.json')
    new=evaluate_records(records,config)
    for key in ('tp','fp','fn','keypoints_labelled','keypoints_measured','pck_hits','pose_success_gt'):
        if old['aggregate'][key]!=new['aggregate'][key]:raise WurError(f'baseline invariant changed: {key}')
    floors=defaultdict(Counter);confidence=defaultdict(list)
    for record in records:
        for roi in record['prediction']['regions']:
            cls=roi['class_name'];floors[cls]['predicted_rois']+=1
            if roi['selected_index'] is None:continue
            points=roi['candidates'][roi['selected_index']]['keypoints']
            if len(points)!=6:continue
            floors[cls]['six_confident']+=int(all(p['usable'] for p in points))
            floors[cls]['first_five_confident']+=int(all(p['usable'] for p in points[:5]))
            for point in points:confidence[cls+'/'+point['name']].append(point['confidence'])
    summary={'status':'PASS','source_run':str(run),'source_predictions_sha256':sha256(run/'predictions.json'),
        'source_metrics_sha256':sha256(run/'metrics.json'),'config_sha256':meta['config_sha256'],
        'source_split':meta['evaluation_split'],'input_count':len(records),'model_improvement_claim':False,
        'GPU_inference_executed':False,'metric_definition_changed':True,'READY_FOR_CUT':False,
        'before':old['aggregate'],'after':new['aggregate'],'roi_confidence_counts':{k:dict(v) for k,v in floors.items()},
        'keypoint_confidence':{k:{'count':len(v),'min':min(v),'max':max(v),'mean':sum(v)/len(v)} for k,v in confidence.items()}}
    new.update(evaluation_scope=meta['evaluation_scope'],split=meta['evaluation_split'],source_image_ids=meta['source_image_ids'],
        config_sha256=meta['config_sha256'],model_bundle_sha256=meta['model_bundle_sha256'],rescored_without_inference=True)
    output.mkdir(parents=True)
    write_json(output/'visibility_audit.json',audit);write_json(output/'metrics_v2.json',new);write_json(output/'comparison.json',summary)
    write_csv(output/'visibility.csv',audit['visibility_rows'],['view','task','split','keypoint_index','keypoint_name','total','v0','v1','v2','valid'])
    pointrows=[dict(keypoint=k,**{key:value for key,value in v.items() if key!='visibility_conditioned'}) for k,v in new['per_keypoint'].items()]
    write_csv(output/'keypoint_errors.csv',pointrows,['keypoint','status','labelled','measured','pck_hits','pck_all_labelled','mean_error_px_conditional'])
    write_csv(output/'roi_evaluability.csv',new['roi_evaluability'],['source_image_id','region_id','class_name','source_annotation_id',
        'STRUCTURAL_POSE_EVALUABLE','structural_reason','reason','READY_FOR_CUT','gt_valid_keypoint_indices','pose_gt_iou','association_ambiguous'])
    write_csv(output/'proxy_groups.csv',[dict(group_id=k,**v) for k,v in new['per_proxy_group'].items()],['group_id',*new['aggregate'].keys()])
    print('PASS offline diagnosis:',output,flush=True);print('BEFORE',old['aggregate']['pose_success_gt'],'NEW EVALUABLE',new['aggregate']['structural_pose_evaluable_gt'],flush=True)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    try:diagnose(a.run,a.dataset,a.output)
    except (WurError,OSError,KeyError,ValueError) as exc:p.exit(2,f'FAIL: {exc}\n')


if __name__=='__main__':main()
