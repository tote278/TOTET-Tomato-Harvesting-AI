"""Offline WUR full RGB -> Detect-predicted crop -> six-point Pose diagnostics."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image,ImageOps
from wur_dataset import (HARVEST,WORKSPACE,DEFAULT_OUTPUT,TASKS,KEYPOINTS,WurError,
                         load_json,write_json,sha256,validate_derivative)
from wur_runtime import yolo_class,check_model
from wur_training import run_log
from wur_end_to_end_core import Config,infer_image
from wur_end_to_end_metrics import evaluate_records
from wur_end_to_end_visuals import save_image_artifacts,export_tables,write_report,gt_diagnostics

DEFAULT_CONFIG=HARVEST/'configs/wur_end_to_end_v1.json'
OUTPUT_ROOT=HARVEST/'reports/wur_end_to_end'
EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}


def utc():return datetime.now(timezone.utc).isoformat()


def read_rgb(path):
    with Image.open(path) as raw:return ImageOps.exif_transpose(raw).convert('RGB')


def read_config(path):
    doc=load_json(path)
    if doc.get('schema')!='wur_end_to_end_config_v1':raise WurError('unsupported end-to-end configuration')
    if doc.get('test_set_tuning') is not False:raise WurError('test-set parameter tuning is forbidden')
    if set(doc['models'])!=set(TASKS):raise WurError('config must specify exactly three WUR models')
    return doc,Config(**doc['parameters'])


def model_evidence(doc,dataset):
    models={}
    for task,spec in doc['models'].items():
        path=(WORKSPACE/spec['path']).resolve()
        if not path.is_file() or path.suffix!='.pt' or sha256(path)!=spec['sha256']:
            raise WurError(f'{task}: checkpoint missing or SHA differs; no download allowed: {path}')
        provenance=path.parent.parent/'run.json'
        if not provenance.is_file():raise WurError('trained WUR run provenance required')
        run=load_json(provenance)
        if run.get('task')!=task or run.get('mode')!='EXPERIMENTAL_UNREVIEWED' or run.get('status')!='COMPLETED':
            raise WurError(f'{task}: expected completed DEV_ONLY run')
        if run['binding'].get('dataset_manifest_sha256')!=sha256(dataset/'manifest.json'):
            raise WurError('model and evaluation dataset versions differ')
        if run['binding'].get('keypoint_order')!=KEYPOINTS:raise WurError('model provenance keypoint schema mismatch')
        models[task]={'path':str(path),'sha256':spec['sha256'],'run_id':path.parent.parent.name,
            'provenance_path':str(provenance),'provenance_sha256':sha256(provenance),
            'training_mode':run['mode'],'training_status':run['status']}
    return models


class OfflineModels:
    def __init__(self,evidence,config,device):
        self.config=config;self.device=device;self.models={}
        factory=yolo_class()
        for task,record in evidence.items():
            model=factory(record['path']);check_model(model,task);self.models[task]=model

    def predict(self,task,image,confidence,nms):
        results=self.models[task].predict(source=image,device=self.device,imgsz=self.config.imgsz,
            conf=confidence,iou=nms,max_det=self.config.max_det,save=False,verbose=False,augment=False)
        result=results[0]
        if tuple(result.orig_shape)!=(image.height,image.width):raise WurError('prediction coordinate frame differs from oriented input')
        if result.boxes is None:return []
        boxes=result.boxes.xyxy.cpu().numpy();conf=result.boxes.conf.cpu().numpy();classes=result.boxes.cls.cpu().numpy()
        keypoints=result.keypoints
        if task!='detect' and keypoints is not None:
            xy=keypoints.xy.cpu().numpy();kpconf=None if keypoints.conf is None else keypoints.conf.cpu().numpy()
            if xy.shape!=(len(boxes),6,2):raise WurError('Pose result keypoint shape is not N x 6 x 2')
        else:xy=kpconf=None
        instances=[]
        for index,(box,score,cls) in enumerate(zip(boxes,conf,classes)):
            if not np.isfinite(box).all() or not np.isfinite(score):raise WurError('nonfinite model output')
            item={'bbox_xyxy_px':[float(x) for x in box],'confidence':float(score),'class_id':int(cls)}
            if task!='detect':
                if int(cls)!=0:raise WurError('unexpected Pose class')
                item['keypoints']=[] if xy is None else [{'xy_roi_px':list(map(float,p)),
                    'confidence':float(kpconf[index,k]) if kpconf is not None else 0.} for k,p in enumerate(xy[index])]
            instances.append(item)
        return instances

    def detect(self,image):return self.predict('detect',image,self.config.detect_conf,self.config.detect_nms_iou)
    def pose(self,task,image):return self.predict(task,image,self.config.pose_conf,self.config.pose_nms_iou)


def select_inputs(args,manifest):
    if args.mode=='evaluate':
        if args.source:raise WurError('--source is not used for dataset evaluation')
        samples=sorted((s for s in manifest['samples'] if s['task']=='detect' and s['split']==args.split),key=lambda s:s['source_image_id'])
        if args.split=='test' and len(samples)!=101:raise WurError('official WUR candidate test membership must contain exactly101 full images')
        selected=[(args.dataset/s['image_relpath'],s) for s in samples]
    else:
        if not args.source or not args.source.exists():raise WurError('--source must exist for image/folder inference')
        if args.mode=='image':
            if not args.source.is_file():raise WurError('image mode requires one file')
            paths=[args.source]
        else:
            if not args.source.is_dir():raise WurError('folder mode requires a directory')
            paths=sorted(p for p in args.source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        selected=[(p,None) for p in paths]
    if not selected:raise WurError('no input images')
    return selected[:args.limit] if args.limit else selected


def new_output(path=None):
    output=Path(path).resolve() if path else OUTPUT_ROOT/f'{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}'
    protected=[HARVEST/'datasets',HARVEST/'models',*[WORKSPACE/p for p in ('laboro_little','datasets','runs','hailo_export')]]
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise WurError('output must stay outside protected data/models')
    output.mkdir(parents=True,exist_ok=False);return output


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('image','folder','evaluate'),required=True)
    p.add_argument('--source',type=Path);p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--split',choices=('val','test'),default='test');p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--output',type=Path);p.add_argument('--device',default='0')
    p.add_argument('--limit',type=int,help='diagnostic subset only, explicitly labelled; omit for full split')
    p.add_argument('--dry-run',action='store_true');return p


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    output=None
    try:
        args.dataset=args.dataset.resolve();doc,config=read_config(args.config)
        validation=validate_derivative(args.dataset)
        if not validation.get('format_valid'):raise WurError('dataset validation FAIL: '+str(validation['errors'][:5]))
        manifest=load_json(args.dataset/'manifest.json');models=model_evidence(doc,args.dataset)
        inputs=select_inputs(args,manifest)
        bundle=hashlib.sha256(json.dumps(models,sort_keys=True).encode()).hexdigest()
        metadata={'schema':'wur_end_to_end_run_v1','created_utc':utc(),'mode':args.mode,
            'evaluation_split':args.split if args.mode=='evaluate' else None,
            'evaluation_scope':'SUBSET_DIAGNOSTIC' if args.limit else 'FULL_SPLIT' if args.mode=='evaluate' else 'INFERENCE_ONLY',
            'input_count':len(inputs),'source_image_ids':[s['source_image_id'] for _,s in inputs if s],
            'dataset_manifest_sha256':sha256(args.dataset/'manifest.json'),'source_coco_sha256':manifest['source_coco_sha256'],
            'config_sha256':sha256(args.config),'parameters':config.dictionary(),'threshold_origin':doc['threshold_origin'],
            'test_set_tuning':False,'models':models,'model_bundle_sha256':bundle,'device':args.device,
            'metrics_status':'PROVISIONAL','training_mode':'EXPERIMENTAL_UNREVIEWED','scene_independence':'UNKNOWN',
            'benchmark_status':'UNKNOWN','cut_readiness_allowed':False,'training_started':False,
            'metric_protocol':'WUR_GT_VISIBILITY_MASK_V2',
            'legacy_all_six_status_retained':True,'READY_FOR_CUT':False,
            'implementation_sha256':{name:sha256(HARVEST/'scripts'/name) for name in
                ('wur_end_to_end.py','wur_end_to_end_core.py','wur_end_to_end_metrics.py','wur_end_to_end_visuals.py')},
            'keypoint_indexing':'JSON/CSV zero-based; skeleton edges one-based; prediction confidence is not GT visibility',
            'ultralytics':importlib.metadata.version('ultralytics')}
        if args.dry_run:
            print(json.dumps(metadata,indent=2));print('PASS dry-run: no model loaded or inference/training executed');return 0
        output=new_output(args.output)
        with run_log(output):
            write_json(output/'run.json',dict(metadata,status='RUNNING'));write_json(output/'frozen_config.json',doc)
            models_runtime=OfflineModels(models,config,args.device);records=[]
            (output/'predictions').mkdir()
            for index,(path,sample) in enumerate(inputs):
                print(f'Inference {index+1}/{len(inputs)}: {path}',flush=True)
                digest=sha256(path)
                if sample and digest!=sample['image_sha256']:raise WurError('source image changed after dataset validation')
                image=read_rgb(path)
                if sample and image.size!=(sample['source_width'],sample['source_height']):raise WurError('oriented full image dimensions differ from source annotations')
                prediction=infer_image(image,models_runtime.detect,models_runtime.pose,config)
                stem=f'{index:04d}-'+(f'image-{sample["source_image_id"]}' if sample else path.stem)
                save_image_artifacts(image,prediction,output,stem,config)
                if sha256(path)!=digest:raise WurError('source image changed during inference')
                record={'source_image':str(path.resolve()),'source_sha256':digest,
                    'source_image_id':sample['source_image_id'] if sample else None,
                    'original_source_image':str(Path(manifest['source_root'])/'images'/sample['source_filename']) if sample else str(path.resolve()),
                    'group_id':sample['group_id'] if sample else 'UNKNOWN','prediction':prediction,
                    'model_bundle_sha256':bundle}
                write_json(output/'predictions'/(stem+'.json'),record)
                # Attach GT only after prediction is complete. Never pass it to crop/model APIs.
                if sample:record['ground_truth']=sample['source_annotations']
                records.append(record)
            metrics=evaluate_records(records,config) if args.mode=='evaluate' else None
            if metrics:
                metrics.update(evaluation_scope=metadata['evaluation_scope'],split=args.split,source_image_ids=metadata['source_image_ids'],
                    model_bundle_sha256=bundle,config_sha256=metadata['config_sha256'])
                write_json(output/'metrics.json',metrics)
                gt_diagnostics(output,records,metrics)
            export_tables(output,records,bundle);write_report(output,records,metadata,metrics)
            write_json(output/'predictions.json',{'metadata':metadata,'images':[{k:v for k,v in r.items() if k!='ground_truth'} for r in records]})
            # Freeze post-run hashes: unexpected checkpoint/config/manifest edits invalidate this run.
            if sha256(args.config)!=metadata['config_sha256'] or sha256(args.dataset/'manifest.json')!=metadata['dataset_manifest_sha256']:
                raise WurError('config/dataset changed during inference')
            if any(sha256(Path(r['path']))!=r['sha256'] for r in models.values()):raise WurError('model changed during inference')
            if any(sha256(HARVEST/'scripts'/name)!=digest for name,digest in metadata['implementation_sha256'].items()):
                raise WurError('implementation changed during inference')
            metadata.update(status='COMPLETED',completed_utc=utc());write_json(output/'run.json',metadata)
            print(f'PASS: {output}',flush=True)
        return 0
    except (WurError,OSError,ValueError,KeyError,RuntimeError) as exc:
        if output is not None:
            write_json(output/'failure.json',{'status':'FAIL','error':str(exc),'training_started':False})
            if (output/'run.json').is_file():
                failed=load_json(output/'run.json');failed.update(status='FAILED',error=str(exc));write_json(output/'run.json',failed)
        p.exit(2,f'FAIL: {exc}\n')


if __name__=='__main__':raise SystemExit(main())
