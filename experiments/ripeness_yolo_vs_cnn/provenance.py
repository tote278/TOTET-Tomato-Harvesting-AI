"""Inspect existing local checkpoint provenance, without optimizer/model changes."""
import os
import sys
from pathlib import Path
from core import read, sha, write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
os.environ['YOLO_CONFIG_DIR']=str(HERE/'runtime/ultralytics')
os.environ['YOLO_AUTOINSTALL']='false'
import torch
import ultralytics
import yaml

cfg=read(HERE/'config.json')
weight=ROOT/cfg['yolo_weights']
# This is the user-owned local checkpoint, never downloaded or executed as a command.
ckpt=torch.load(weight,map_location='cpu',weights_only=False)
args=ckpt.get('train_args',{})
model=ckpt.get('ema') or ckpt.get('model')
summary=read(ROOT/'runs/detect/cherry_yolo11n/pipeline_summary.json')
paths=['datasets/cherry_tomato/data.yaml','datasets/cherry_tomato/manifest.json',
       'laboro_little/annotations/train.json','laboro_little/annotations/test.json',
       'runs/detect/cherry_yolo11n/args.yaml','runs/detect/cherry_yolo11n/results.csv',
       'runs/detect/cherry_yolo11n/pipeline_summary.json','scripts/predict.py',
       'runs/logs/train-20261029-142958-23376.log']
result={'weights_path':str(weight),'weights_sha256':sha(weight),'model_names':model.names,
        'checkpoint_keys':list(ckpt),'checkpoint_epoch':ckpt.get('epoch'),'checkpoint_date':ckpt.get('date'),
        'checkpoint_ultralytics_version':ckpt.get('version'),'train_args':args,
        'checkpoint_train_metrics':ckpt.get('train_metrics'),'pipeline_summary':summary,
        'input_hashes':{p:sha(ROOT/p) for p in paths},
        'environment':{'python':sys.version,'executable':sys.executable,'torch':torch.__version__,
                       'ultralytics':ultralytics.__version__,'cuda_available':torch.cuda.is_available(),
                       'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        'source_split_evidence':'Checkpoint data path matches current YAML; original pipeline summary validates 231/58/73. No immutable historical manifest hash embedded in checkpoint.',
        'historical_test_evaluation':True,'test_never_used_for_yolo_tuning':'UNKNOWN',
        'classification':'EXPLORATORY; baseline YOLO on laptop PT, no HEF equivalence claim',
        'inference_config':cfg['yolo'],'inference_basis':'scripts/predict.py conf=.25 imgsz=640; args.yaml iou=.7 max_det=300; recorded Laboro baseline in CHECKPOINT.md',
        'git_initialized':False}
write(HERE/'evidence/provenance.json',result)
print('YOLO SHA256',result['weights_sha256'])
print('Checkpoint',result['checkpoint_epoch'],result['checkpoint_date'],result['checkpoint_ultralytics_version'])
print('Names',result['model_names'])
print('Environment',result['environment'])
