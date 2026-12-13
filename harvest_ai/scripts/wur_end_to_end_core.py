"""Prediction-only geometry and instance association; accepts no ground truth."""
from __future__ import annotations
from dataclasses import dataclass,asdict
import math
from wur_dataset import KEYPOINTS,SKELETONS,DETECT_NAMES,WurError


@dataclass(frozen=True)
class Config:
    detect_conf:float=.5
    detect_nms_iou:float=.7
    pose_conf:float=.25
    pose_nms_iou:float=.7
    keypoint_conf:float=.5
    required_keypoints:int=6
    context_margin:float=.15
    min_roi_side:int=8
    association_iou:float=.3
    association_gap:float=.15
    match_iou:float=.5
    gt_ambiguity_gap:float=.1
    pck_diagonal:float=.05
    imgsz:int=640
    max_det:int=300

    def __post_init__(self):
        for name in ('detect_conf','detect_nms_iou','pose_conf','pose_nms_iou','keypoint_conf',
                     'association_iou','association_gap','match_iou','gt_ambiguity_gap','pck_diagonal'):
            if not 0<getattr(self,name)<=1:raise WurError(f'invalid {name}')
        if not 0<=self.context_margin<=2:raise WurError('context margin must be between 0 and 2 per side')
        if self.required_keypoints!=6:raise WurError('this protocol requires all six semantic keypoints')
        if self.imgsz<32 or self.imgsz%32 or self.min_roi_side<1 or self.max_det<1:raise WurError('invalid size/count setting')

    def dictionary(self):return asdict(self)


def iou(a,b):
    area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(area(a)+area(b)-intersection,1e-12)


def xywh_to_xyxy(box):
    x,y,w,h=box;return [x,y,x+w,y+h]


def crop_transform(box,size,margin):
    if len(box)!=4 or not all(math.isfinite(x) for x in box):raise WurError('nonfinite/invalid predicted bbox')
    width,height=size;x1,y1,x2,y2=box
    x1,x2=max(0.,min(width,x1)),max(0.,min(width,x2))
    y1,y2=max(0.,min(height,y1)),max(0.,min(height,y2))
    if x2<=x1 or y2<=y1:raise WurError('empty predicted bbox')
    dx,dy=(x2-x1)*margin,(y2-y1)*margin
    left,top=max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy))
    right,bottom=min(width,math.ceil(x2+dx)),min(height,math.ceil(y2+dy))
    return {'source_size_px':[width,height],'detector_bbox_clipped_xyxy_px':[x1,y1,x2,y2],
        'crop_xyxy_px':[left,top,right,bottom],'crop_size_px':[right-left,bottom-top],
        'context_margin_fraction_per_side':margin,'roi_to_source':[[1,0,left],[0,1,top],[0,0,1]],
        'source_to_roi':[[1,0,-left],[0,1,-top],[0,0,1]],
        'coordinate_frame':'EXIF-oriented source pixels; crop is not resized on disk',
        'pose_coordinates':'Ultralytics Results already undo internal resize/letterbox; apply translation only'}


def map_points(points,transform):
    left,top=transform['crop_xyxy_px'][:2]
    return [[float(x+left),float(y+top)] for x,y in points]


def project_candidate(candidate,transform,config):
    box=candidate['bbox_xyxy_px']
    if len(box)!=4 or not all(math.isfinite(v) for v in box):raise WurError('invalid Pose bbox')
    points=candidate.get('keypoints',[]);projected=[];w,h=transform['crop_size_px']
    for index,point in enumerate(points):
        xy=point['xy_roi_px'];confidence=float(point['confidence'])
        if len(xy)!=2 or not all(math.isfinite(v) for v in [*xy,confidence]):raise WurError('nonfinite Pose keypoint')
        projected.append({'index':index,'xy_roi_px':list(map(float,xy)),
            'xy_source_px':map_points([xy],transform)[0],'confidence':confidence,
            'usable':bool(confidence>=config.keypoint_conf and 0<=xy[0]<=w and 0<=xy[1]<=h)})
    pbox=map_points([box[:2],box[2:]],transform)
    return {'bbox_xyxy_roi_px':list(box),'bbox_xyxy_source_px':pbox[0]+pbox[1],
        'confidence':float(candidate['confidence']),'keypoints':projected,
        'keypoint_confidence_is_visibility':False}


def choose_pose(candidates,detect_box,transform,config):
    projected=[project_candidate(c,transform,config) for c in candidates]
    ranked=[]
    for index,candidate in enumerate(projected):
        score=iou(candidate['bbox_xyxy_source_px'],detect_box);candidate['association_iou']=score
        if candidate['confidence']>=config.pose_conf and score>=config.association_iou:
            ranked.append((score,index))
    result={'candidates':projected,'selected_index':None,'status':'UNKNOWN','reason':'NO_POSE_INSTANCE' if not candidates else 'NO_POSE_ASSOCIATION'}
    if not ranked:return result
    ranked.sort(reverse=True)
    if len(ranked)>1 and ranked[0][0]-ranked[1][0]<config.association_gap:
        result.update(status='AMBIGUOUS',reason='MULTIPLE_POSE_INSTANCES_MATCH_DETECT_BOX');return result
    index=ranked[0][1];best=projected[index]
    result['selected_index']=index
    if len(best['keypoints'])!=6:result['reason']='INVALID_KEYPOINT_SHAPE';return result
    if sum(point['usable'] for point in best['keypoints'])<config.required_keypoints:
        result['reason']='INSUFFICIENT_KEYPOINT_CONFIDENCE';return result
    result.update(status='SUCCESS',reason='UNIQUE_ANCHOR_MATCH_AND_SIX_CONFIDENT_POINTS');return result


def infer_image(image,detect,pose,config):
    """detect(image)->boxes; pose(task,crop)->instances. GT cannot enter this API."""
    detections=detect(image);regions=[]
    for index,det in enumerate(detections):
        if det['class_id'] not in (2,3) or det['confidence']<config.detect_conf:continue
        name=DETECT_NAMES[det['class_id']];category='6kp_'+name
        region={'region_id':len(regions),'detection_index':index,'class_id':det['class_id'],'class_name':name,
            'detect_confidence':float(det['confidence']),'bbox_xyxy_source_px':list(det['bbox_xyxy_px']),
            'pose_task':name+'_pose','keypoint_names':KEYPOINTS[category],'skeleton':SKELETONS[category],
            'pose_attempted':False,'transform':None,'candidates':[],'selected_index':None,'status':'UNKNOWN','reason':'INVALID_ROI'}
        regions.append(region)
        try:transform=crop_transform(det['bbox_xyxy_px'],image.size,config.context_margin)
        except WurError:continue
        region['transform']=transform;region['bbox_xyxy_source_px']=transform['detector_bbox_clipped_xyxy_px']
        if min(transform['crop_size_px'])<config.min_roi_side:region['reason']='ROI_TOO_SMALL';continue
        crop=image.crop(transform['crop_xyxy_px']);region['pose_attempted']=True
        candidates=pose(region['pose_task'],crop)
        region.update(choose_pose(candidates,region['bbox_xyxy_source_px'],transform,config))
        for candidate in region['candidates']:
            for point in candidate['keypoints']:
                point['name']=region['keypoint_names'][point['index']] if point['index']<6 else 'INVALID_INDEX'
    for region in regions:
        region.update(legacy_all_six_status=region['status'],STRUCTURAL_POSE_EVALUABLE=None,
            structural_evaluation_reason='REQUIRES_POST_INFERENCE_GT_VISIBILITY_MASK',READY_FOR_CUT=False)
    states={region['status'] for region in regions}
    status='UNKNOWN' if not regions else 'SUCCESS' if states=={'SUCCESS'} else 'PARTIAL' if 'SUCCESS' in states else 'AMBIGUOUS' if 'AMBIGUOUS' in states else 'UNKNOWN'
    return {'status':status,'reason':'NO_STRUCTURAL_ROI' if not regions else 'SEE_REGION_STATUSES',
        'source_size_px':list(image.size),'detections':detections,'regions':regions,
        'pose_input':'PREDICTED_DETECT_BOX_PLUS_CONTEXT_ONLY','metrics_status':'PROVISIONAL',
        'scene_independence':'UNKNOWN','STRUCTURAL_POSE_EVALUABLE':None,'READY_FOR_CUT':False,'cut_readiness_allowed':False}
