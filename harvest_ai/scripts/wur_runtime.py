"""Independent WUR runtime with explicit data-review gates and local artifacts only."""
from __future__ import annotations
import argparse
import contextlib
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from wur_dataset import HARVEST,DEFAULT_OUTPUT,TASKS,KEYPOINTS,WurError,load_json,sha256,write_json,validate_derivative

MODEL_ROOT=HARVEST/'models/wur_structural'
PRETRAIN={'detect':HARVEST.parent/'yolo11n.pt','peduncle_pose':HARVEST/'models/pretrained/yolo11n-pose.pt',
          'petiole_pose':HARVEST/'models/pretrained/yolo11n-pose.pt'}


def assert_task_ready(manifest,task):
    if manifest.get('scene_independence')!='VERIFIED':raise WurError('scene-group independence still UNKNOWN; manual split review required')
    if manifest.get('task_readiness',{}).get(task,{}).get('status')!='READY_FOR_TRAINING':raise WurError(f'{task} is NOT_READY; reviewed candidate selection required')
    samples=[s for s in manifest['samples'] if s['task']==task]
    if not samples or {s['split'] for s in samples}!={'train','val','test'}:raise WurError('reviewed train/val/test samples required')
    for sample in samples:
        review=sample.get('review_evidence',{})
        if sample.get('review_status')!='REVIEWED' or review.get('coverage_complete') is not True or review.get('annotations_verified') is not True or not review.get('reviewer') or not review.get('reviewed_utc'):
            raise WurError('per-sample review evidence is incomplete')
    if not manifest.get('curation',{}).get('reviews_sha256'):raise WurError('curation provenance is missing')


def validate_resume_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to(MODEL_ROOT.resolve()):raise WurError('resume must use an interrupted checkpoint from the isolated WUR model directory')
    if not path.is_file():raise WurError(f'resume checkpoint missing: {path}')
    return path


def check_dataset(root,task,require_ready=False):
    root=Path(root).resolve();report=validate_derivative(root)
    if report['errors']:raise WurError('dataset format/hash validation failed: '+str(report['errors'][:5]))
    manifest=load_json(root/'manifest.json')
    if require_ready:
        assert_task_ready(manifest,task)
        curation=manifest['curation']
        for file,key in (('reviews.json','reviews_sha256'),('split_review.json','split_review_sha256')):
            if not (root/file).is_file() or sha256(root/file)!=curation.get(key):raise WurError('review provenance hash mismatch')
    samples=[s for s in manifest['samples'] if s['task']==task]
    return manifest,report,samples


class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for stream in self.streams:stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:stream.flush()
    def isatty(self):return False


@contextlib.contextmanager
def local_log(action,task,folder=None):
    folder=Path(folder) if folder is not None else HARVEST/'reports/logs';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'wur-{task}-{action}-{datetime.now():%Y%m%d-%H%M%S-%f}.log'
    print(f'Local stdout/stderr log: {path}')
    with path.open('x',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:yield path
        except BaseException:
            import traceback
            traceback.print_exc();raise


def yolo_class():
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['WANDB_MODE']='disabled'
    os.environ.pop('ULTRALYTICS_API_KEY',None)
    from ultralytics.utils import SETTINGS
    # Process-only overrides: do not rewrite the user's global settings file.
    for key in ('sync','clearml','comet','dvc','mlflow','raytune','tensorboard','wandb'):
        dict.__setitem__(SETTINGS,key,False)
    dict.__setitem__(SETTINGS,'api_key','')
    from ultralytics.utils.events import events
    events.enabled=False
    from ultralytics import YOLO
    return YOLO


def check_model(model,task):
    expected='pose' if TASKS[task]['pose'] else 'detect'
    if model.task!=expected:raise WurError(f'checkpoint task mismatch: {model.task} != {expected}')
    names=[str(model.names[k]) for k in sorted(model.names)]
    if names!=TASKS[task]['names']:raise WurError(f'checkpoint taxonomy mismatch: {names}')
    if expected=='pose' and list(model.model.model[-1].kpt_shape)!=[6,3]:raise WurError('checkpoint does not have six 3D keypoint channels')


def train_main(task,argv=None):
    from wur_training import single_main
    return single_main(task,argv)


def metrics_summary(metrics,names):
    out={'aggregate':{k:float(v) for k,v in metrics.results_dict.items()},'per_class':[]}
    for index,cls in enumerate(metrics.box.ap_class_index):
        out['per_class'].append({'class_id':int(cls),'class_name':names[int(cls)],'precision':float(metrics.box.p[index]),
            'recall':float(metrics.box.r[index]),'mAP50':float(metrics.box.ap50[index]),'mAP50_95':float(metrics.box.ap[index])})
    return out


def _iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def keypoint_errors(model,root,samples,task,device):
    names=KEYPOINTS[TASKS[task]['source_category']];errors={name:[] for name in names};labelled=dict.fromkeys(names,0);missed=0;targets=0
    for sample in sorted(samples,key=lambda s:s['sample_id']):
        target_id=int(sample['sample_id'].rsplit('ann',1)[1]);row_index=sample['source_annotation_ids'].index(target_id)
        rows=[list(map(float,line.split())) for line in (root/sample['label_relpath']).read_text().splitlines() if line.strip()]
        w,h=sample['width'],sample['height'];gt=[]
        for row in rows:
            x,y,bw,bh=row[1:5];gt.append(((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h))
        result=model.predict(str(root/sample['image_relpath']),conf=.25,device=device,save=False,verbose=False)[0]
        pred=result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
        candidates=sorted(((_iou(a,b),i,j) for i,a in enumerate(gt) for j,b in enumerate(pred)),reverse=True);usedg=set();usedp=set();matches={}
        for overlap,i,j in candidates:
            if overlap>=.5 and i not in usedg and j not in usedp:matches[i]=j;usedg.add(i);usedp.add(j)
        targets+=1;row=rows[row_index]
        for index,name in enumerate(names):
            x,y,v=row[5+3*index:8+3*index]
            if not v:continue
            labelled[name]+=1
            if row_index not in matches or result.keypoints is None:continue
            j=matches[row_index];point=result.keypoints.xy[j,index].cpu().numpy()
            if result.keypoints.conf is not None and float(result.keypoints.conf[j,index])<.5:continue
            error=float(np.linalg.norm(point-np.asarray([x*w,y*h])))
            errors[name].append((error,error/math.hypot(gt[row_index][2]-gt[row_index][0],gt[row_index][3]-gt[row_index][1])))
        if row_index not in matches:missed+=1
    return {'matching':'one-to-one greedy bbox IoU >=0.5; primary source annotation per ROI only; kp confidence >=0.5',
        'target_annotations':targets,'unmatched_target_annotations':missed,'units':'original-resolution crop pixels, not millimeters',
        'per_keypoint':{name:{'labelled':labelled[name],'measured':len(values),'mean_error_px':float(np.mean([e for e,_ in values])) if values else None,
            'pck_005_bbox_diagonal_all_labelled':sum(n<=.05 for _,n in values)/labelled[name] if labelled[name] else None}
            for name,values in errors.items()}}


def evaluate_main(argv=None):
    p=argparse.ArgumentParser(description='Evaluate reviewed WUR Detect/Pose with local metrics and explicit taxonomy.')
    p.add_argument('--task',choices=TASKS,default='detect');p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--weights',type=Path);p.add_argument('--split',choices=('val','test'),default='test');p.add_argument('--device',default='0');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(argv)
    try:
        manifest,report,samples=check_dataset(a.dataset,a.task,require_ready=not a.dry_run)
        if a.dry_run:print(json.dumps({'format_valid':report['format_valid'],'training_review':manifest.get('task_readiness',{}).get(a.task,{}),'no_inference':True},indent=2));return 0
        if not a.weights or not a.weights.is_file():raise WurError('--weights must point to a trained WUR checkpoint')
        with local_log('evaluate',a.task):
            model=yolo_class()(str(a.weights.resolve()));check_model(model,a.task)
            name=f'{a.split}-{datetime.now():%Y%m%d-%H%M%S-%f}'
            result=model.val(data=str(a.dataset.resolve()/a.task/'data.yaml'),split=a.split,device=a.device,workers=0,plots=True,
                project=str(MODEL_ROOT/a.task/'evaluation'),name=name,save_json=True)
            output=Path(result.save_dir);summary=metrics_summary(result,TASKS[a.task]['names'])
            matrix=result.confusion_matrix.matrix.tolist();summary['confusion_matrix']={'rows':'predicted incl background','columns':'true incl background','labels':TASKS[a.task]['names']+['background'],'counts':matrix}
            if a.task=='detect':
                mat=np.asarray(matrix);summary['peduncle_petiole_confusion']={'true_petiole_predicted_peduncle':float(mat[2,3]),'true_peduncle_predicted_petiole':float(mat[3,2]),
                    'fraction_of_true_petiole':float(mat[2,3]/max(mat[:,3].sum(),1)),'fraction_of_true_peduncle':float(mat[3,2]/max(mat[:,2].sum(),1))}
            else:summary['keypoint_errors']=keypoint_errors(model,a.dataset.resolve(),[s for s in samples if s['split']==a.split],a.task,a.device)
            summary.update(task=a.task,split=a.split,source_commit=manifest['source_commit'],dataset_manifest_sha256=sha256(a.dataset/'manifest.json'),cut_readiness_allowed=False)
            write_json(output/'structural_metrics.json',summary);print(output)
        return 0
    except (WurError,OSError) as exc:p.exit(2,str(exc)+'\n')


def predict_main(argv=None):
    p=argparse.ArgumentParser(description='WUR structural predictions only; no ripeness/pedicel associations or robot decisions.')
    p.add_argument('--task',choices=TASKS,default='detect');p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--device',default='0');p.add_argument('--conf',type=float,default=.25);p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
    try:
        if not a.weights.is_file() or not a.source.exists():raise WurError('weights/source must exist')
        if not 0<a.conf<1:raise WurError('conf must lie in (0,1)')
        if a.dry_run:print('DRY RUN: prediction paths exist; no model loaded.');return 0
        with local_log('predict',a.task):
            model=yolo_class()(str(a.weights.resolve()));check_model(model,a.task)
            output=MODEL_ROOT/a.task/'predictions'/f'predict-{datetime.now():%Y%m%d-%H%M%S-%f}';results=[]
            for result in model.predict(str(a.source),device=a.device,conf=a.conf,stream=True,save=True,save_txt=True,save_conf=True,project=str(output.parent),name=output.name):
                instances=[]
                if result.boxes is not None:
                    for i,box in enumerate(result.boxes):
                        cls=int(box.cls.item());item={'class_id':cls,'class_name':TASKS[a.task]['names'][cls],'confidence':float(box.conf.item()),'bbox_xyxy_px':box.xyxy[0].tolist()}
                        if result.keypoints is not None:item.update(keypoint_names=KEYPOINTS[TASKS[a.task]['source_category']],keypoints_xy_px=result.keypoints.xy[i].tolist(),keypoint_confidence=result.keypoints.conf[i].tolist() if result.keypoints.conf is not None else None)
                        instances.append(item)
                results.append({'source':str(result.path),'instances':instances})
            write_json(output/'structural_predictions.json',{'task':a.task,'structural_only':True,'ripeness':'unknown','fruit_pedicel_links':None,'cut_readiness_allowed':False,'results':results})
            print(output)
        return 0
    except (WurError,OSError) as exc:p.exit(2,str(exc)+'\n')
