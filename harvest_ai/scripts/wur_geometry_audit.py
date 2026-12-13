"""Validation-only, saved-prediction geometry audit. No model or inference calls."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import math
from pathlib import Path
import numpy as np
from wur_dataset import HARVEST,DEFAULT_OUTPUT,KEYPOINTS,TASKS,WurError,load_json,write_json,sha256,validate_derivative
from wur_end_to_end_core import Config,iou,xywh_to_xyxy
from wur_end_to_end_metrics import evaluate_records,assignment
from wur_end_to_end_visuals import write_csv
from wur_e2e_diagnose import visibility_audit

TARGETS={'peduncle/Pd_end','petiole/Pd'}
CATEGORIES=('DETECT_MISS','BBOX_CROP_ERROR','INSTANCE_ASSOCIATION_SUSPECT','KEYPOINT_LOCALIZATION_ERROR',
            'ANNOTATION_INCONSISTENCY','UNKNOWN','GEOMETRY_PASS','DETECT_FALSE_POSITIVE')


def check_region(region,config):
    """Independently recompute stored coordinate/schema/confidence invariants."""
    errors=[];cls=region['class_name'];expected=KEYPOINTS['6kp_'+cls]
    if region['keypoint_names']!=expected:errors.append('SCHEMA_ORDER')
    transform=region.get('transform')
    if not transform:return errors
    l,t,r,b=transform['crop_xyxy_px'];w,h=r-l,b-t
    if transform['crop_size_px']!=[w,h] or min(w,h)<=0:errors.append('CROP_SIZE')
    if transform['roi_to_source']!=[[1,0,l],[0,1,t],[0,0,1]]:errors.append('ROI_TO_SOURCE_MATRIX')
    if transform['source_to_roi']!=[[1,0,-l],[0,1,-t],[0,0,1]]:errors.append('SOURCE_TO_ROI_MATRIX')
    for ci,candidate in enumerate(region['candidates']):
        box=candidate['bbox_xyxy_roi_px'];expected_box=[box[0]+l,box[1]+t,box[2]+l,box[3]+t]
        if not np.allclose(expected_box,candidate['bbox_xyxy_source_px'],atol=1e-8,rtol=0):errors.append(f'C{ci}:BOX_TRANSLATION')
        if len(candidate['keypoints'])!=6:errors.append(f'C{ci}:POINT_COUNT')
        for k,point in enumerate(candidate['keypoints']):
            if k>=6 or point['name']!=expected[k] or point['index']!=k:errors.append(f'C{ci}:K{k}:POINT_NAME')
            x,y=point['xy_roi_px'];px,py=point['xy_source_px']
            if max(abs(px-x-l),abs(py-y-t))>1e-8:errors.append(f'C{ci}:K{k}:POINT_TRANSLATION')
            usable=point['confidence']>=config.keypoint_conf and 0<=x<=w and 0<=y<=h
            if bool(point['usable'])!=usable:errors.append(f'C{ci}:K{k}:CONFIDENCE_MASK')
    return errors


def point_diagnostics(ann,region,config):
    cls='peduncle' if ann['class_id']==2 else 'petiole';names=KEYPOINTS['6kp_'+cls]
    selected=None if region is None or region.get('selected_index') is None else region['candidates'][region['selected_index']]
    crop=None if region is None or region.get('transform') is None else region['transform']['crop_xyxy_px']
    diagonal=math.hypot(ann['bbox'][2],ann['bbox'][3]);points=[]
    for k,name in enumerate(names):
        x,y,v=ann['keypoints'][3*k:3*k+3];pred=None if selected is None or len(selected['keypoints'])!=6 else selected['keypoints'][k]
        valid=v in (1,2);distance=math.dist(pred['xy_source_px'],[x,y]) if valid and pred else None
        outside=bool(valid and crop and not(crop[0]<=x<=crop[2] and crop[1]<=y<=crop[3]))
        points.append({'keypoint':cls+'/'+name,'index':k,'gt_visibility':v,'gt_valid':valid,
            'gt_xy_source_px':[x,y] if valid else None,'pred_xy_source_px':pred['xy_source_px'] if pred else None,
            'confidence':pred['confidence'] if pred else None,'usable':pred['usable'] if pred else False,
            'error_px':distance,'normalized_error':distance/diagonal if distance is not None else None,
            'pck_hit':bool(distance<=config.pck_diagonal*diagonal) if distance is not None and pred['usable'] else False,
            'outside_crop':outside,'outside_gt_bbox':bool(valid and not(ann['bbox'][0]<=x<=ann['bbox'][0]+ann['bbox'][2]
                and ann['bbox'][1]<=y<=ann['bbox'][1]+ann['bbox'][3]))})
    return points


def classify_case(ann,region,match,points):
    """Observed failure partition, not a verdict on physical annotation correctness."""
    base={'physical_cause_confirmed':False,'annotation_review_status':'UNKNOWN','READY_FOR_CUT':False}
    if region is None:return dict(base,category='DETECT_MISS',reason='NO_SAME_CLASS_ONE_TO_ONE_MATCH_AT_FROZEN_IOU',observed_evidence_confirmed=True)
    if any(p['outside_crop'] for p in points):return dict(base,category='BBOX_CROP_ERROR',
        reason='LABELLED_GT_POINT_OUTSIDE_ACTUAL_POSE_CROP',observed_evidence_confirmed=True)
    if match and (match.get('association_ambiguous') or region['status']=='AMBIGUOUS' or match.get('alternative_instance_suspect')):
        return dict(base,category='INSTANCE_ASSOCIATION_SUSPECT',reason='COMPETING_INSTANCE_OR_AMBIGUOUS_ASSOCIATION',observed_evidence_confirmed=False)
    if match and match.get('status')=='POSE_WRONG_INSTANCE_OR_GEOMETRY':
        return dict(base,category='BBOX_CROP_ERROR',reason='POSE_BOX_GT_IOU_BELOW_FROZEN_THRESHOLD',observed_evidence_confirmed=True)
    if match and match.get('STRUCTURAL_GEOMETRY_PASS'):return dict(base,category='GEOMETRY_PASS',reason='ALL_LABELLED_POINTS_PASS_FROZEN_CONFIDENCE_AND_PCK',observed_evidence_confirmed=True)
    if any(p['gt_valid'] and p['usable'] and not p['pck_hit'] for p in points):
        return dict(base,category='KEYPOINT_LOCALIZATION_ERROR',reason='CONFIDENT_POINT_DISAGREES_WITH_PROVIDED_GT',observed_evidence_confirmed=True)
    return dict(base,category='UNKNOWN',reason='NO_CLEAR_MATCH_OR_INSUFFICIENT_CONFIDENT_GEOMETRY_EVIDENCE',observed_evidence_confirmed=False)


def load_validation_run(validation,root):
    validation,root=Path(validation).resolve(),Path(root).resolve()
    done=load_json(validation/'completed.json');plan=load_json(validation/'plan.json')
    if done.get('status')!='PASS' or plan['split']!='val' or plan['input_count']!=104:raise WurError('completed validation104 required')
    if sha256(root/'manifest.json')!=plan['dataset_manifest_sha256']:raise WurError('validation dataset binding differs')
    if sha256(validation/'recommended_config.json')!=done['recommended_config_sha256']:raise WurError('frozen recommended config changed')
    return plan,load_json(validation/'recommendation.json')['candidate_id']


def replay_mode(validation,candidate,mode,manifest,expected_ids):
    folder=validation/candidate/mode;doc=load_json(folder/'predictions.json');saved=load_json(folder/'metrics.json')
    if doc['split']!='val' or saved['split']!='val':raise WurError('geometry analysis is validation-only')
    records=doc['images'];ids=[r['source_image_id'] for r in records]
    if len(records)!=104 or set(ids)!=set(expected_ids) or len(set(ids))!=104:raise WurError('validation104 membership mismatch')
    lookup={s['source_image_id']:s for s in manifest['samples'] if s['task']=='detect' and s['split']=='val'}
    primary=defaultdict(set)
    for s in manifest['samples']:
        if s['task']!='detect' and s['split']=='val':primary[s['source_image_id']].add(int(s['sample_id'].rsplit('ann',1)[1]))
    for record in records:
        anns=lookup[record['source_image_id']]['source_annotations']
        record['ground_truth']=[a for a in anns if a['id'] in primary[record['source_image_id']]] if mode=='gt_roi' else anns
    cfg=Config(**doc['parameters']);replayed=evaluate_records(records,cfg)
    if replayed['aggregate']!=saved['aggregate'] or replayed['per_keypoint']!=saved['per_keypoint']:
        raise WurError(f'saved/replayed scoring differs: {candidate}/{mode}')
    return records,cfg,replayed


def analyse_mode(candidate,mode,records,config,metrics):
    rows=[];cases=[];checks=[];matrices=defaultdict(list);region_count=0;point_count=0
    matching={(m['source_image_id'],m['region_id']):m for m in metrics['matches']}
    matched_gt={(m['source_image_id'],m['source_annotation_id']):m for m in metrics['matches']}
    for record in records:
        image_id=record['source_image_id'];gt=[a for a in record['ground_truth'] if a['class_id'] in (2,3)]
        regions={r['region_id']:r for r in record['prediction']['regions']}
        for region in regions.values():
            region_count+=1;point_count+=sum(len(c['keypoints']) for c in region['candidates'])
            issues=check_region(region,config)
            if issues:checks.append({'candidate':candidate,'mode':mode,'image_id':image_id,'region_id':region['region_id'],'errors':issues})
        for ann in gt:
            match=matched_gt.get((image_id,ann['id']));region=regions[match['region_id']] if match else None
            points=point_diagnostics(ann,region,config);cls='peduncle' if ann['class_id']==2 else 'petiole'
            alternatives=[]
            if region and region['selected_index'] is not None:
                selected=region['candidates'][region['selected_index']];current=iou(selected['bbox_xyxy_source_px'],xywh_to_xyxy(ann['bbox']))
                for other in gt:
                    if other['id']==ann['id'] or other['class_id']!=ann['class_id']:continue
                    score=iou(selected['bbox_xyxy_source_px'],xywh_to_xyxy(other['bbox']))
                    if score>=config.match_iou and score>current+config.gt_ambiguity_gap:
                        alternatives.append({'source_annotation_id':other['id'],'pose_bbox_iou':score})
                if alternatives:match=dict(match,alternative_instance_suspect=True)
                for p in points:
                    if not p['usable'] or p['pred_xy_source_px'] is None:continue
                    for j,name in enumerate(KEYPOINTS['6kp_'+cls]):
                        x,y,v=ann['keypoints'][3*j:3*j+3]
                        if v:matrices[cls,p['index'],j].append(math.dist(p['pred_xy_source_px'],[x,y])/math.hypot(ann['bbox'][2],ann['bbox'][3]))
            result=classify_case(ann,region,match,points)
            case={'case_id':f'{candidate}-{mode}-img{image_id}-ann{ann["id"]}',
                'candidate':candidate,'roi_mode':mode,'source_image_id':image_id,'source_annotation_id':ann['id'],
                'source_image':record['source_image'],'group_id':record.get('group_id','UNKNOWN'),'class_name':cls,
                'region_id':region['region_id'] if region else None,'match':match,'gt_annotation':ann,'region':region,
                'points':points,'alternative_gt_instances':alternatives,**result}
            case['worst_confident_error_px']=max((p['error_px'] for p in points if p['gt_valid'] and p['usable'] and p['error_px'] is not None),default=0.)
            cases.append(case)
            for p in points:rows.append({k:v for k,v in case.items() if k in ('case_id','candidate','roi_mode','source_image_id','source_annotation_id','group_id','class_name','category')}|p)
        for rid,region in regions.items():
            if (image_id,rid) not in matching:
                cases.append({'case_id':f'{candidate}-{mode}-img{image_id}-fpR{rid}','candidate':candidate,'roi_mode':mode,
                    'source_image_id':image_id,'source_annotation_id':None,'source_image':record['source_image'],
                    'group_id':record.get('group_id','UNKNOWN'),'class_name':region['class_name'],'region_id':rid,
                    'gt_annotation':None,'region':region,'points':[],'match':None,'alternative_gt_instances':[],
                    'category':'DETECT_FALSE_POSITIVE','reason':'UNMATCHED_PREDICTED_STRUCTURAL_BOX',
                    'physical_cause_confirmed':False,'annotation_review_status':'UNKNOWN','READY_FOR_CUT':False,'worst_confident_error_px':0.})
    matrix=[]
    for (cls,i,j),values in matrices.items():
        matrix.append({'class_name':cls,'predicted_index':i,'GT_index':j,'count':len(values),'mean_normalized_error':float(np.mean(values))})
    return {'candidate':candidate,'mode':mode,'cases':cases,'point_rows':rows,'consistency_errors':checks,
        'regions_checked':region_count,'predicted_points_checked':point_count,'cross_index_distance_matrix':matrix,
        'primary_category_counts':dict(Counter(c['category'] for c in cases)),
        'matched_GT_roi_with_points_outside_crop':sum(any(p['outside_crop'] for p in c['points']) for c in cases),
        'per_keypoint':metrics['per_keypoint'],'aggregate':metrics['aggregate']}


def select_gallery(analyses,recommended):
    chosen={}
    def add(case,priority):
        key=case['case_id']
        if key not in chosen:chosen[key]=dict(case,priority_reasons=[])
        if priority not in chosen[key]['priority_reasons']:chosen[key]['priority_reasons'].append(priority)
    main=analyses[recommended,'expanded_roi']['cases'];oracle=analyses['baseline','gt_roi']['cases']
    for values,label in ((main,'predicted'),(oracle,'oracle_control')):
        for key in sorted(TARGETS):
            candidates=[c for c in values if any(p['keypoint']==key and p['gt_valid'] and p['usable'] for p in c['points'])]
            candidates.sort(key=lambda c:max((p['error_px'] or 0 for p in c['points'] if p['keypoint']==key),default=0),reverse=True)
            for case in candidates[:8]:add(case,label+'_large_'+key)
        for case in [c for c in values if c['category']=='GEOMETRY_PASS'][:8]:add(case,label+'_geometry_pass')
    for category in ('DETECT_MISS','BBOX_CROP_ERROR','INSTANCE_ASSOCIATION_SUSPECT','UNKNOWN','DETECT_FALSE_POSITIVE'):
        values=sorted([c for c in main if c['category']==category],key=lambda c:-c['worst_confident_error_px'])
        for case in values[:8]:add(case,category)
    # Annotation consistency is never auto-confirmed. Coordinate co-location is only a review prompt.
    for case in oracle:
        valid=[p for p in case['points'] if p['gt_valid']]
        if len({tuple(p['gt_xy_source_px']) for p in valid})<len(valid):
            add(case,'GT_POINT_COLOCATION_REVIEW_ONLY')
            if sum('GT_POINT_COLOCATION_REVIEW_ONLY' in c['priority_reasons'] for c in chosen.values())>=4:break
    return list(chosen.values())


def raw_cache_check(validation,analyses,root):
    """Check saved projected points against cached raw ROI results, without predicting."""
    import hashlib
    from PIL import Image,ImageOps
    cache=validation/'cache';index={}
    for file in cache.glob('*.json'):
        if file.name=='namespace.json':continue
        doc=load_json(file);r=doc['request']
        if r['split']!='val':raise WurError('non-validation cache')
        index[r['task'],tuple(r['image_size']),r['RGB_sha256']]=doc['instances']
    images={};checked=0;errors=[];unavailable=[]
    for (candidate,mode),analysis in analyses.items():
        seen=set()
        for case in analysis['cases']:
            region=case['region']
            if not region or not region.get('transform') or (case['source_image_id'],region['region_id']) in seen:continue
            seen.add((case['source_image_id'],region['region_id']))
            source=case['source_image']
            if source not in images:
                with Image.open(source) as im:images[source]=ImageOps.exif_transpose(im).convert('RGB')
            crop=images[source].crop(region['transform']['crop_xyxy_px'])
            pixel=hashlib.sha256(crop.tobytes()).hexdigest();key=(region['pose_task'],crop.size,pixel)
            raw=index.get(key)
            if raw is None:unavailable.append(case['case_id']);continue
            projected=region['candidates'];checked+=1
            same=len(raw)==len(projected)
            if same:
                for a,b in zip(raw,projected):
                    if a['bbox_xyxy_px']!=b['bbox_xyxy_roi_px'] or a['confidence']!=b['confidence']:same=False;break
                    if len(a['keypoints'])!=len(b['keypoints']):same=False;break
                    for p,q in zip(a['keypoints'],b['keypoints']):
                        if p['xy_roi_px']!=q['xy_roi_px'] or p['confidence']!=q['confidence']:same=False;break
            if not same:errors.append(case['case_id'])
    return {'cached_ROI_results_checked':checked,'missing_cache_cases':unavailable,'cache_to_projected_mismatches':errors,
            'inference_executed':False,'limitation':'cache checks adapter/serialization geometry, not learned physical keypoint identity'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.dataset.resolve();validation=a.validation.resolve();output=a.output.resolve()
    try:
        if output.exists():raise WurError('refusing existing audit output')
        if not output.is_relative_to((HARVEST/'reports').resolve()):raise WurError('audit artifacts must remain in harvest_ai/reports')
        report=validate_derivative(root)
        if not report['format_valid']:raise WurError('derivative validation failed')
        manifest=load_json(root/'manifest.json');plan,recommended=load_validation_run(validation,root)
        source_audit=visibility_audit(root)
        analyses={};replay=[]
        # Reuse every saved configuration for code invariants; only frozen baseline/recommended for causal tables/gallery.
        for candidate in plan['candidate_parameters']:
            for mode in ('gt_roi','predicted_roi','expanded_roi'):
                records,cfg,metrics=replay_mode(validation,candidate,mode,manifest,plan['source_image_ids'])
                analysis=analyse_mode(candidate,mode,records,cfg,metrics)
                replay.append({k:analysis[k] for k in ('candidate','mode','regions_checked','predicted_points_checked','consistency_errors')})
                if candidate in ('baseline',recommended):analyses[candidate,mode]=analysis
        gallery=select_gallery(analyses,recommended);cache=raw_cache_check(validation,analyses,root)
        output.mkdir(parents=True)
        write_json(output/'source_visibility_audit.json',source_audit);write_json(output/'replay_checks.json',replay)
        write_json(output/'cache_geometry_checks.json',cache)
        write_json(output/'analyses.json',{candidate+'/'+mode:analysis for (candidate,mode),analysis in analyses.items()})
        main_analysis=analyses[recommended,'expanded_roi']
        fields=['case_id','candidate','roi_mode','source_image_id','source_annotation_id','region_id','class_name','group_id','category','reason',
            'observed_evidence_confirmed','physical_cause_confirmed','annotation_review_status','worst_confident_error_px','READY_FOR_CUT']
        write_csv(output/'failure_cases.csv',main_analysis['cases'],fields)
        write_csv(output/'validation_keypoints.csv',[r for analysis in analyses.values() for r in analysis['point_rows']],
            ['case_id','candidate','roi_mode','source_image_id','source_annotation_id','class_name','group_id','category','keypoint','index','gt_visibility','gt_valid',
             'gt_xy_source_px','pred_xy_source_px','confidence','usable','error_px','normalized_error','pck_hit','outside_crop','outside_gt_bbox'])
        point_summary=[]
        for (candidate,mode),analysis in analyses.items():
            for key,stats in analysis['per_keypoint'].items():
                values=[r for r in analysis['point_rows'] if r['keypoint']==key]
                point_summary.append({'candidate':candidate,'roi_mode':mode,'keypoint':key,**{k:v for k,v in stats.items() if k!='visibility_conditioned'},
                    'outside_actual_crop':sum(r['outside_crop'] for r in values),
                    'visible_in_matched_ROI':sum(r['gt_valid'] and r['pred_xy_source_px'] is not None for r in values)})
        write_csv(output/'per_keypoint.csv',point_summary,['candidate','roi_mode','keypoint','status','labelled','measured','mean_error_px_conditional','pck_all_labelled',
            'outside_actual_crop','visible_in_matched_ROI'])
        write_json(output/'cross_index_distances.json',{candidate+'/'+mode:a['cross_index_distance_matrix'] for (candidate,mode),a in analyses.items()})
        from wur_geometry_visuals import render_review_pack
        render_review_pack(gallery,analyses,output,root)
        from wur_geometry_evidence import supplement
        supplemental=supplement(output,root,manifest,recommended,cfg.pck_diagonal,validation)
        summary={'status':'PASS' if not any(r['consistency_errors'] for r in replay) and not cache['cache_to_projected_mismatches'] and not source_audit['geometry_or_visibility_mismatches'] else 'FAIL',
            'scope':'VALIDATION_104_ONLY','validation_run':str(validation),'recommended_candidate_frozen':recommended,
            'recommended_config_sha256':sha256(validation/'recommended_config.json'),'source_images':plan['source_image_ids'],
            'source_COCO_YOLO_mismatches':source_audit['geometry_or_visibility_mismatches'],'saved_modes_replayed':len(replay),
            'regions_checked':sum(r['regions_checked'] for r in replay),'predicted_points_checked':sum(r['predicted_points_checked'] for r in replay),
            'consistency_error_count':sum(len(r['consistency_errors']) for r in replay),'main_failure_partition':main_analysis['primary_category_counts'],
            'gallery_cases':len(gallery),'READY_FOR_CUT':False,'annotation_edits':0,'inference_executed':False,'test_used_for_parameter_selection':False}
        summary['supplemental']=supplemental
        write_json(output/'summary.json',summary);print(summary,flush=True)
    except (WurError,OSError,ValueError,KeyError) as exc:p.exit(2,f'FAIL: {exc}\n')


if __name__=='__main__':main()
