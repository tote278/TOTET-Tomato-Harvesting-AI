"""Pure saved-output diagnostics. No model, inference, NMS or runtime setters."""
from pathlib import Path
import sys,math
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wur_end_to_end_core import iou,xywh_to_xyxy
from wur_end_to_end_metrics import one_to_one

NAMES=('tomato','main_stem','peduncle','petiole')

def best_gt_reference(prediction,truth):
    candidates=[a for a in truth if a['class_id']==prediction['class_id']]
    if not candidates:return {'same_class_gt_count':0,'max_iou':None,'annotation_id':None,
        'reason':'NO_SAME_CLASS_SOURCE_GT_NOT_PROOF_OF_OBJECT_ABSENCE'}
    value,ann=max([(iou(prediction['bbox_xyxy_source_px'],xywh_to_xyxy(a['bbox'])),a['id']) for a in candidates])
    return {'same_class_gt_count':len(candidates),'max_iou':value,'annotation_id':ann,'reason':'RETAINED_BOX_VS_EXISTING_GT'}

def score_matches(predictions,truth,threshold=.5):
    for pred in predictions:
        if pred['class_id'] not in range(4) or len(pred['bbox_xyxy_source_px'])!=4 or not all(math.isfinite(x) for x in [*pred['bbox_xyxy_source_px'],pred['confidence']]):
            raise ValueError('invalid saved detection')
    pairs=one_to_one(predictions,truth,threshold);usedp={p for p,g,v in pairs};usedg={g for p,g,v in pairs}
    counts={name:{'tp':0,'fp':0,'fn':0} for name in NAMES}
    for p,g,value in pairs:counts[NAMES[truth[g]['class_id']]]['tp']+=1
    for p,pred in enumerate(predictions):
        if p not in usedp:counts[NAMES[pred['class_id']]]['fp']+=1
    for g,ann in enumerate(truth):
        if g not in usedg:counts[NAMES[ann['class_id']]]['fn']+=1
    return {'per_class':counts,'aggregate':{k:sum(c[k] for c in counts.values()) for k in ('tp','fp','fn')},
        'pairs':[{'prediction_index':p,'gt_index':g,'annotation_id':truth[g]['id'],'iou':value} for p,g,value in pairs],
        'unmatched_prediction_indices':[p for p in range(len(predictions)) if p not in usedp],
        'unmatched_gt_indices':[g for g in range(len(truth)) if g not in usedg]}

def miss_evidence(ann,hef,fp32,threshold=.5,*,fp32_gt_assigned=False):
    target=xywh_to_xyxy(ann['bbox'])
    h=[(iou(p['bbox_xyxy_source_px'],target),i,p) for i,p in enumerate(hef) if p['class_id']==ann['class_id']]
    f=[(iou(p['bbox_xyxy_source_px'],target),i,p) for i,p in enumerate(fp32) if p['class_id']==ann['class_id']]
    hb=max(h,key=lambda x:x[0],default=(0,None,None));fb=max(f,key=lambda x:x[0],default=(0,None,None))
    crossing=False;crossing_pairs=[]
    for hi,p in enumerate(hef):
        if p['class_id']!=ann['class_id']:continue
        for fi,q in enumerate(fp32):
            if q['class_id']!=ann['class_id']:continue
            overlap=iou(p['bbox_xyxy_source_px'],q['bbox_xyxy_source_px'])
            if fp32_gt_assigned and overlap>=.5 and iou(q['bbox_xyxy_source_px'],target)>=threshold and iou(p['bbox_xyxy_source_px'],target)<threshold:
                crossing=True;crossing_pairs.append({'hef_index':hi,'fp32_index':fi,'paired_bbox_iou':overlap})
    observation='FP32_GT_MATCH_NOT_RETAINED_BY_HEF' if fp32_gt_assigned and fb[0]>=threshold and hb[0]<threshold else \
        'QUALIFYING_FP32_CANDIDATE_NOT_ASSIGNED_TO_THIS_GT' if fb[0]>=threshold and not fp32_gt_assigned else \
        'BOTH_RETAINED_BEST_CANDIDATES_BELOW_MATCH_IOU' if 0<fb[0]<threshold and 0<hb[0]<threshold else \
        'NO_RETAINED_GT_MATCH_PRE_NMS_UNAVAILABLE'
    return {'observation':observation,'root_cause':'UNKNOWN_PRE_NMS_UNAVAILABLE',
        'hef_best_iou':hb[0],'hef_best_index':hb[1],'fp32_best_iou':fb[0],'fp32_best_index':fb[1],
        'observed_match_boundary_crossing':crossing,'boundary_crossing_pairs':crossing_pairs,
        'confidence_suppression':'UNKNOWN','nms_suppression':'UNKNOWN','quantization_cause':'UNKNOWN',
        'proposal_cap_cause':'UNKNOWN','annotation_correctness':'UNKNOWN_NO_NEW_REVIEW'}

def postfilter_evidence(predictions,threshold,saved_floor,truth):
    visible=[p for p in predictions if p['confidence']>=threshold]
    complete=threshold>=saved_floor
    return {'requested_floor':threshold,'saved_floor':saved_floor,'operation':'FILTER_SAVED_POST_NMS_ONLY_NO_NEW_NMS',
        'complete_for_requested_floor':complete,'visible_retained':visible,
        'metrics':score_matches(visible,truth) if complete else None,
        'limitation':'No boxes below original floor can be recovered; no inference or effective runtime override implied.'}

def cap_evidence(predictions,per_class_cap,global_cap):
    counts=Counter(p['class_id'] for p in predictions)
    return {'counts':dict(counts),'per_class_cap':per_class_cap,'global_cap':global_cap,
        'observed_output_cap_saturated':any(n>=per_class_cap for n in counts.values()) or len(predictions)>=global_cap,
        'internal_pre_nms_truncation':'UNKNOWN','implementation_equivalence':'UNKNOWN'}
