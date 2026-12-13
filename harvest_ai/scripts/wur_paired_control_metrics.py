"""Pure paired post-NMS diagnostics. Observations never certify anatomy or causes."""
import math
import numpy as np
from harvest_ai.scripts.wur_detect_saved_audit import score_matches,best_gt_reference,NAMES,iou,xywh_to_xyxy
from harvest_ai.scripts.wur_end_to_end_metrics import one_to_one

def compare(reference,candidate,truth):
    a=score_matches(reference,truth);b=score_matches(candidate,truth)
    am={p['annotation_id']:p for p in a['pairs']};bm={p['annotation_id']:p for p in b['pairs']}
    ag={p['prediction_index']:p['annotation_id'] for p in a['pairs']};bg={p['prediction_index']:p['annotation_id'] for p in b['pairs']}
    targets=[]
    for p in candidate:
        x,y,r,s=p['bbox_xyxy_source_px'];targets.append({'class_id':p['class_id'],'bbox':[x,y,r-x,s-y]})
    matched=one_to_one(reference,targets,.5);pairs=[];by_reference={}
    by_ann={p['id']:p for p in truth}
    for ai,bi,overlap in matched:
        pa,pb=reference[ai],candidate[bi];delta=np.asarray(pb['bbox_xyxy_source_px'])-pa['bbox_xyxy_source_px']
        same=ag.get(ai) if ag.get(ai) is not None and ag.get(ai)==bg.get(bi) else None
        diagonal=math.hypot(*by_ann[same]['bbox'][2:]) if same is not None else None
        corner=float(np.linalg.norm(delta.reshape(2,2),axis=1).max())
        row={'class_id':pa['class_id'],'class_name':NAMES[pa['class_id']],
            'reference_index':ai,'candidate_index':bi,'bbox_pair_iou':overlap,
            'reference_score':pa['confidence'],'candidate_score':pb['confidence'],
            'candidate_minus_reference_score':pb['confidence']-pa['confidence'],
            'corner_delta_source_px':delta.tolist(),'max_abs_corner_source_px':float(np.abs(delta).max()),
            'max_corner_L2_source_px':corner,'same_GT_annotation_id':same,
            'corner_L2_fraction_GT_diagonal':corner/diagonal if diagonal else None,
            'physical_same_instance':'UNKNOWN_POSITION_ASSOCIATION_PROXY'}
        pairs.append(row);by_reference[ai]=bi
    rows=[]
    for ann in truth:
        ai=am.get(ann['id']);bi=bm.get(ann['id'])
        transition='BOTH_MATCH' if ai and bi else 'REFERENCE_ONLY_MATCH' if ai else 'CANDIDATE_ONLY_MATCH' if bi else 'BOTH_MISS'
        best_a=max((iou(p['bbox_xyxy_source_px'],xywh_to_xyxy(ann['bbox'])) for p in reference if p['class_id']==ann['class_id']),default=None)
        best_b=max((iou(p['bbox_xyxy_source_px'],xywh_to_xyxy(ann['bbox'])) for p in candidate if p['class_id']==ann['class_id']),default=None)
        observation=transition
        if ai and not bi:
            pi=by_reference.get(ai['prediction_index'])
            if pi is not None and iou(candidate[pi]['bbox_xyxy_source_px'],xywh_to_xyxy(ann['bbox']))<.5:
                observation='RETAINED_PAIRED_BOX_CROSSES_GT_IOU_BOUNDARY'
            elif best_b is None:observation='NO_RETAINED_SAME_CLASS_CANDIDATE_CAUSE_UNKNOWN'
            else:observation='REFERENCE_GT_MATCH_NOT_ASSIGNED_TO_CANDIDATE_CAUSE_UNKNOWN'
        rows.append({'annotation_id':ann['id'],'class_id':ann['class_id'],'class_name':NAMES[ann['class_id']],
            'GT_bbox_xywh':ann['bbox'],'transition':transition,'failure_observation':observation,
            'reference_prediction_index':ai['prediction_index'] if ai else None,'candidate_prediction_index':bi['prediction_index'] if bi else None,
            'reference_IoU':ai['iou'] if ai else None,'candidate_IoU':bi['iou'] if bi else None,
            'reference_best_retained_IoU':best_a,'candidate_best_retained_IoU':best_b,
            'quantization_only_cause':'UNKNOWN','annotation_correctness':'UNKNOWN_NO_NEW_REVIEW'})
    candidates=[]
    for label,preds,scored in [('REFERENCE',reference,a),('CANDIDATE',candidate,b)]:
        for pi in scored['unmatched_prediction_indices']:
            p=preds[pi]
            if p['class_id'] not in (2,3):continue
            other=[q for q in pairs if q['reference_index' if label=='REFERENCE' else 'candidate_index']==pi]
            candidates.append({'backend_role':label,'prediction_index':pi,'class_id':p['class_id'],
                'class_name':NAMES[p['class_id']],'score':p['confidence'],'bbox_xyxy_source_px':p['bbox_xyxy_source_px'],
                **best_gt_reference(p,truth),'other_backend_box_agreement':bool(other),
                'other_backend_pair_IoU':other[0]['bbox_pair_iou'] if other else None,
                'review_status':'PROPOSED_UNREVIEWED','physical_visibility':'UNKNOWN_REQUIRES_REVIEW',
                'GT_edit_or_verdict_created':False})
    return {'reference_metrics':a,'candidate_metrics':b,'pairs':pairs,'GT':rows,'coverage_candidates':candidates,
        'unmatched_reference_predictions':len(reference)-len(pairs),'unmatched_candidate_predictions':len(candidate)-len(pairs),
        'matching':'class-aware one-to-one bboxIoU>=0.50','quantization_only_cause':'UNKNOWN','READY_FOR_CUT':False}
