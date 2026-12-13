"""Post-inference diagnostics on full-source GT. Never supplies GT to a model."""
from __future__ import annotations
from collections import Counter,defaultdict
import math
import numpy as np
from wur_dataset import KEYPOINTS
from wur_end_to_end_core import iou,xywh_to_xyxy


def assignment(cost):
    """Rectangular Hungarian assignment, rows <= columns; no extra dependency."""
    n,m=cost.shape;u=[0.]*(n+1);v=[0.]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
    for row in range(1,n+1):
        p[0]=row;j0=0;minimum=[float('inf')]*(m+1);used=[False]*(m+1)
        while True:
            used[j0]=True;i0=p[j0];delta=float('inf');j1=0
            for j in range(1,m+1):
                if used[j]:continue
                current=float(cost[i0-1,j-1])-u[i0]-v[j]
                if current<minimum[j]:minimum[j]=current;way[j]=j0
                if minimum[j]<delta:delta=minimum[j];j1=j
            for j in range(m+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minimum[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    return [(p[j]-1,j-1) for j in range(1,m+1) if p[j]]


def one_to_one(predictions,truth,threshold):
    if not predictions or not truth:return []
    # Dummy unmatched rows/columns; cardinality takes precedence over IoU.
    n,m=len(predictions),len(truth);weight=np.zeros((n,n+m));scores={}
    for i,pred in enumerate(predictions):
        for j,target in enumerate(truth):
            overlap=iou(pred['bbox_xyxy_source_px'],xywh_to_xyxy(target['bbox']))
            if pred['class_id']==target['class_id'] and overlap>=threshold:
                weight[i,j]=n+m+1+overlap;scores[i,j]=overlap
    return [(i,j,scores[i,j]) for i,j in assignment(-weight) if (i,j) in scores]


def clutter_tags(annotations):
    structures=[a for a in annotations if a['class_id'] in (1,2,3)]
    crossing=any(a['class_id']!=b['class_id'] and iou(xywh_to_xyxy(a['bbox']),xywh_to_xyxy(b['bbox']))>0
        for i,a in enumerate(structures) for b in structures[i+1:])
    return {'multiple_structures':len(structures)>=4,'cross_class_bbox_overlap_proxy':crossing,
            'limitation':'bbox overlap and counts are automatic clutter proxies, not confirmed physical crossings'}


def finish(count,errors):
    out=dict(count);ratio=lambda n,d:n/d if d else None
    for key in ('tp','fp','fn','predicted_rois','eligible_rois','pose_success_rois','ground_truth',
                'pose_success_gt','ambiguous_gt_matches','keypoints_labelled','keypoints_measured','pck_hits',
                'ground_truth_pose_evaluable','matched_gt_mask_rois','roi_pose_gt_mask_confident',
                'structural_pose_evaluable_gt','structural_geometry_pass_gt','pose_gt_mismatch','pose_identity_comparisons'):
        out.setdefault(key,0)
    out.update(precision=ratio(out['tp'],out['tp']+out['fp']),recall=ratio(out['tp'],out['ground_truth']),
        roi_eligibility_rate=ratio(out['eligible_rois'],out['predicted_rois']),
        detect_roi_to_pose_success_rate=ratio(out['pose_success_rois'],out['predicted_rois']),
        eligible_roi_to_pose_success_rate=ratio(out['pose_success_rois'],out['eligible_rois']),
        end_to_end_success_rate_all_gt=ratio(out['pose_success_gt'],out['ground_truth']),
        structural_pose_evaluable_rate_all_gt=ratio(out['structural_pose_evaluable_gt'],out['ground_truth_pose_evaluable']),
        gt_mask_confident_rate_matched_rois=ratio(out['roi_pose_gt_mask_confident'],out['matched_gt_mask_rois']),
        structural_geometry_pass_rate_all_gt=ratio(out['structural_geometry_pass_gt'],out['ground_truth_pose_evaluable']),
        pose_bbox_identity_or_geometry_mismatch_rate=ratio(out['pose_gt_mismatch'],out['pose_identity_comparisons']),
        pck_all_labelled=ratio(out['pck_hits'],out['keypoints_labelled']),
        keypoint_measurement_coverage=ratio(out['keypoints_measured'],out['keypoints_labelled']),
        mean_keypoint_error_px_conditional=float(np.mean(errors)) if errors else None,
        median_keypoint_error_px_conditional=float(np.median(errors)) if errors else None,
        p95_keypoint_error_px_conditional=float(np.percentile(errors,95)) if errors else None)
    return out


def evaluate_records(records,config):
    totals=Counter();byclass=defaultdict(Counter);errors=[];classerrors=defaultdict(list)
    bykp=defaultdict(lambda: {'labelled':0,'measured':0,'pck_hits':0,'errors':[],'visibility':{}})
    for cls in ('peduncle','petiole'):
        for name in KEYPOINTS['6kp_'+cls]:bykp[cls+'/'+name]
    byscene=defaultdict(Counter);byslice=defaultdict(Counter);sceneerrors=defaultdict(list);sliceerrors=defaultdict(list)
    matches=[];misses=[];image_rows=[];roi_evaluability=[]
    for record in records:
        pred=record['prediction']['regions'];allgt=record['ground_truth'];gt=[a for a in allgt if a['class_id'] in (2,3)]
        tags=clutter_tags(allgt);source_id=record['source_image_id'];local=Counter();localerrors=[]
        def add(cls,key,n=1):totals[key]+=n;byclass[cls][key]+=n;local[key]+=n
        for region in pred:
            cls=region['class_name'];add(cls,'predicted_rois')
            add(cls,'eligible_rois',int(region['pose_attempted']))
            add(cls,'pose_success_rois',int(region['status']=='SUCCESS'))
            add(cls,'status_'+region['status']);add(cls,'reason_'+region['reason'])
        for ann in gt:
            cls='peduncle' if ann['class_id']==2 else 'petiole';add(cls,'ground_truth')
            if any(v in (1,2) for v in ann['keypoints'][2::3]):add(cls,'ground_truth_pose_evaluable')
            for k,name in enumerate(KEYPOINTS['6kp_'+cls]):
                visibility=ann['keypoints'][3*k+2]
                if visibility:
                    add(cls,'keypoints_labelled');stats=bykp[cls+'/'+name];stats['labelled']+=1
                    stats['visibility'].setdefault(str(visibility),{'labelled':0,'measured':0,'errors':[]})['labelled']+=1
        pairs=one_to_one(pred,gt,config.match_iou);matchedp={i for i,_,_ in pairs};matchedg={j for _,j,_ in pairs}
        for index,region in enumerate(pred):
            if index not in matchedp:
                add(region['class_name'],'fp')
                roi_evaluability.append({'source_image_id':source_id,'region_id':region['region_id'],
                    'class_name':region['class_name'],'STRUCTURAL_POSE_EVALUABLE':None,
                    'reason':'NO_MATCHED_GT_INSTANCE','READY_FOR_CUT':False})
        for index,ann in enumerate(gt):
            if index not in matchedg:
                cls='peduncle' if ann['class_id']==2 else 'petiole';add(cls,'fn')
                misses.append({'source_image_id':source_id,'source_annotation_id':ann['id'],'class_name':cls,
                    'reason':'DETECT_MISSED_NO_POSE_OPPORTUNITY','clutter_tags':tags})
        for i,j,overlap in pairs:
            region,ann=pred[i],gt[j];cls=region['class_name'];add(cls,'tp')
            competitors=[iou(region['bbox_xyxy_source_px'],xywh_to_xyxy(other['bbox'])) for k,other in enumerate(gt)
                         if k!=j and other['class_id']==ann['class_id']]
            ambiguous=any(score>=config.match_iou and score>=overlap-config.gt_ambiguity_gap for score in competitors)
            match={'source_image_id':source_id,'region_id':region['region_id'],'source_annotation_id':ann['id'],
                'class_name':cls,'detect_gt_iou':overlap,'status':region['status'],'association_ambiguous':ambiguous,
                'keypoint_errors':[],'pose_gt_iou':None,'clutter_tags':tags,
                'gt_valid_keypoint_indices':[k for k,v in enumerate(ann['keypoints'][2::3]) if v in (1,2)],
                'STRUCTURAL_POSE_EVALUABLE':False,'STRUCTURAL_GEOMETRY_PASS':False,'READY_FOR_CUT':False,
                'structural_reason':'NO_UNAMBIGUOUS_POSE_INSTANCE'}
            matches.append(match)
            roi_evaluability.append(match)
            if ambiguous:add(cls,'ambiguous_gt_matches');continue
            required=match['gt_valid_keypoint_indices']
            if not required:match['structural_reason']='NO_VALID_GT_KEYPOINTS'
            else:add(cls,'matched_gt_mask_rois')
            if region['status']=='AMBIGUOUS' or region['selected_index'] is None:continue
            selected=region['candidates'][region['selected_index']]
            if len(selected['keypoints'])!=6:continue
            mask_confident=bool(required) and all(selected['keypoints'][k]['usable'] for k in required)
            if mask_confident:add(cls,'roi_pose_gt_mask_confident')
            pose_iou=iou(selected['bbox_xyxy_source_px'],xywh_to_xyxy(ann['bbox']));match['pose_gt_iou']=pose_iou
            add(cls,'pose_identity_comparisons')
            if pose_iou<config.match_iou:
                match['status']='POSE_WRONG_INSTANCE_OR_GEOMETRY';match['structural_reason']=match['status'];add(cls,'pose_gt_mismatch');continue
            # Reject a selected pose that fits another GT instance equally well or better.
            if any(other['class_id']==ann['class_id'] and k!=j and
                   iou(selected['bbox_xyxy_source_px'],xywh_to_xyxy(other['bbox']))>=pose_iou-config.gt_ambiguity_gap
                   and iou(selected['bbox_xyxy_source_px'],xywh_to_xyxy(other['bbox']))>=config.match_iou for k,other in enumerate(gt)):
                match['association_ambiguous']=True;add(cls,'ambiguous_gt_matches');continue
            if region['status']=='SUCCESS':add(cls,'pose_success_gt')
            match['STRUCTURAL_POSE_EVALUABLE']=mask_confident
            match['structural_reason']='NO_VALID_GT_KEYPOINTS' if not required else 'ALL_GT_VALID_POINTS_CONFIDENT' if mask_confident else 'MISSING_CONFIDENCE_ON_GT_VALID_POINT'
            if mask_confident:add(cls,'structural_pose_evaluable_gt')
            diagonal=math.hypot(ann['bbox'][2],ann['bbox'][3])
            for k,point in enumerate(selected['keypoints']):
                x,y,v=ann['keypoints'][3*k:3*k+3]
                if not v or not point['usable']:continue
                distance=math.dist(point['xy_source_px'],[x,y]);hit=int(distance<=config.pck_diagonal*diagonal)
                add(cls,'keypoints_measured');add(cls,'pck_hits',hit);errors.append(distance);classerrors[cls].append(distance);localerrors.append(distance)
                if region['status']!='SUCCESS':add(cls,'keypoints_measured_from_partial_roi')
                stats=bykp[cls+'/'+point['name']];stats['measured']+=1;stats['pck_hits']+=hit;stats['errors'].append(distance)
                visibility=stats['visibility'][str(v)];visibility['measured']+=1;visibility['errors'].append(distance)
                match['keypoint_errors'].append({'name':point['name'],'gt_visibility':v,'error_px':distance,
                    'error_normalized_by_gt_bbox_diagonal':distance/diagonal,'pck_hit':bool(hit)})
            if mask_confident and len(match['keypoint_errors'])==len(required) and all(p['pck_hit'] for p in match['keypoint_errors']):
                match['STRUCTURAL_GEOMETRY_PASS']=True;add(cls,'structural_geometry_pass_gt')
        group=record.get('group_id','UNKNOWN');byscene[group].update(local);sceneerrors[group].extend(localerrors)
        for name in ('multiple_structures','cross_class_bbox_overlap_proxy'):
            key=f'{name}={tags[name]}';byslice[key].update(local);sliceerrors[key].extend(localerrors)
        image_rows.append({'source_image_id':source_id,'group_id':group,'status':record['prediction']['status'],
                           'counts':finish(local,localerrors),'clutter_tags':tags})
    points={}
    for key,stats in bykp.items():
        points[key]={k:v for k,v in stats.items() if k not in ('errors','visibility')}
        points[key]['mean_error_px_conditional']=float(np.mean(stats['errors'])) if stats['errors'] else None
        points[key]['status']='EVALUABLE_GT_PRESENT' if stats['labelled'] else 'NOT_EVALUABLE_NO_GT'
        points[key]['pck_all_labelled']=stats['pck_hits']/stats['labelled'] if stats['labelled'] else None
        points[key]['visibility_conditioned']={v:{'labelled':s['labelled'],'measured':s['measured'],
            'mean_error_px_conditional':float(np.mean(s['errors'])) if s['errors'] else None} for v,s in stats['visibility'].items()}
    return {'metrics_status':'PROVISIONAL','benchmark_status':'UNKNOWN','scene_independence':'UNKNOWN',
        'metric_protocol':'WUR_GT_VISIBILITY_MASK_V2','READY_FOR_CUT':False,
        'evaluation_mask_policy':'per-instance source GT visibility in {1,2}; v0 excluded from scoring only; all six schema channels retained; no prediction credit for excluded points',
        'STRUCTURAL_POSE_EVALUABLE_definition':'unambiguous Detect/GT and Pose/GT box association plus confidence on every GT-labelled point; not an accuracy or cutting claim',
        'pose_input':'PREDICTED_DETECT_ROI_ONLY','gt_roi_pose_metrics':'SEPARATE_PROTOCOL_NOT_COMPUTED_HERE',
        'matching':'class-aware one-to-one maximum-cardinality assignment, then maximum IoU; ambiguous GT identity excluded from coordinate errors',
        'denominators':'conditional errors on confident points of unambiguous matched selected instances, including partial UNKNOWN poses; all-GT PCK keeps every labelled target, with missing/unusable points as no hit; strict ROI success still requires all six confident points',
        'thresholds':config.dictionary(),'aggregate':finish(totals,errors),
        'per_class':{name:finish(byclass[name],classerrors[name]) for name in ('peduncle','petiole')},
        'per_keypoint':points,'per_proxy_group':{k:finish(v,sceneerrors[k]) for k,v in byscene.items()},
        'clutter_slices':{k:finish(v,sliceerrors[k]) for k,v in byslice.items()},'images':image_rows,
        'matches':matches,'roi_evaluability':roi_evaluability,
        'detect_misses_no_pose_opportunity':misses,'cut_readiness_allowed':False}
