"""Standalone WUR training control. CheckOnly never constructs a model.

Only the user starts the execution branch. Official review gates are unchanged.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.metadata
import json
import logging
import os
import struct
import sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4

from wur_dataset import (HARVEST,DEFAULT_OUTPUT,TASKS,KEYPOINTS,WurError,load_json,
                         write_json,sha256,validate_derivative,verify_source)
from wur_runtime import MODEL_ROOT,PRETRAIN,Tee,assert_task_ready,check_model,yolo_class,local_log

DEV_ROOT=HARVEST/'models/wur_structural_dev_only'
LOCK_PATH=HARVEST/'models/.wur-training.lock'
POLICY=HARVEST/'configs/wur_dev_only_binding.json'
REPORT_ROOT=HARVEST/'reports'
ORDER=('detect','peduncle_pose','petiole_pose')
DEV_MODE='EXPERIMENTAL_UNREVIEWED'


def utc():return datetime.now(timezone.utc).isoformat()


@contextlib.contextmanager
def fresh_label_scan(module=None):
    """Force a fresh scan with valid in-memory metadata, without disk cache I/O."""
    if module is None:
        import ultralytics.data.dataset as module
    old_load,old_save=module.load_dataset_cache_file,module.save_dataset_cache_file
    def no_cache(*args,**kwargs):raise FileNotFoundError('WUR integrity policy requires a fresh label scan')
    def memory_only_save(prefix,path,x,version):
        # Ultralytics 8.4.192 adds this metadata inside its disk-save helper;
        # YOLODataset.get_labels() consumes it even when no file is written.
        x['version']=version
    module.load_dataset_cache_file=no_cache
    module.save_dataset_cache_file=memory_only_save
    try:yield
    finally:module.load_dataset_cache_file, module.save_dataset_cache_file=old_load,old_save


class TrainingLock:
    """Kernel-held lock: killed processes release it; persistent file is not a PID lock."""
    def __init__(self,path=None):self.path=Path(path or LOCK_PATH);self.file=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('a+b');self.file.seek(0,2)
        if self.file.tell()==0:self.file.write(b' ');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close();self.file=None
            raise WurError('another WUR training/check process holds the lock; wait for it to exit (do not delete the lock file)') from exc
        return self
    def __exit__(self,*args):
        if self.file:
            self.file.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.file,fcntl.LOCK_UN)
            self.file.close();self.file=None


def verify_binding(root,policy):
    root=Path(root).resolve()
    if root!=Path(policy['dataset_root']).resolve():raise WurError('DEV_ONLY is bound to the current audited derivative, not another dataset')
    for rel,digest in policy['files'].items():
        path=(root/rel).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path)!=digest:
            raise WurError(f'DEV_ONLY dataset checksum mismatch: {rel}; FAIL, re-audit required')


def verify_splits(manifest,splits,duplicates):
    assignments={str(a['source_image_id']):a for a in splits['assignments']}
    if len(assignments)!=len(splits['assignments']):raise WurError('duplicate source assignment')
    bysource={};bygroup={}
    for sample in manifest['samples']:
        sid=str(sample['source_image_id']);assigned=assignments.get(sid)
        if not assigned or any(sample[key]!=assigned[key] for key in ('group_id','split')):
            raise WurError(f'split assignment mismatch: source {sid}')
        if sid in bysource and bysource[sid]!=sample['split']:raise WurError('source duplicate leakage')
        bysource[sid]=sample['split']
    # Include quarantined endpoints: they can connect two otherwise separate groups.
    for sid,a in assignments.items():
        if a['group_id'] in bygroup and bygroup[a['group_id']]!=a['split']:raise WurError('group duplicate leakage')
        bygroup[a['group_id']]=a['split']
    edges=[(p['image_a'],p['image_b']) for p in duplicates.get('near_duplicate_candidates',[])]
    for field in ('sha256_duplicate_groups','pixel_sha256_duplicate_groups'):
        for ids in duplicates.get(field,[]):edges.extend((ids[0],other) for other in ids[1:])
    for a,b in edges:
        left,right=assignments.get(str(a)),assignments.get(str(b))
        if left is None or right is None:raise WurError('duplicate endpoint missing from split assignments')
        if left['split']!=right['split'] or left['group_id']!=right['group_id']:
            raise WurError(f'known duplicate leakage: {a}, {b}')


def environment(device):
    import torch
    if struct.calcsize('P')!=8:raise WurError('64-bit Python required')
    versions={name:importlib.metadata.version(name) for name in ('torch','ultralytics','numpy','Pillow','PyYAML')}
    if device!='cpu':
        if not device.isdigit() or not torch.cuda.is_available() or int(device)>=torch.cuda.device_count():
            raise WurError(f'CUDA device {device} unavailable; no automatic CPU fallback')
        gpu=torch.cuda.get_device_name(int(device))
    else:gpu=None
    return {'python':sys.version,'executable':sys.executable,'packages':versions,
            'cuda_available':torch.cuda.is_available(),'cuda':torch.version.cuda,'device':device,'gpu':gpu}


def resume_record(checkpoint,task,dev_only,binding):
    checkpoint=Path(checkpoint).resolve();base=(DEV_ROOT if dev_only else MODEL_ROOT).resolve()
    if not checkpoint.is_relative_to(base/task/'runs') or checkpoint.name!='last.pt' or checkpoint.parent.name!='weights':
        raise WurError('resume requires isolated matching-task weights/last.pt; Laboro/other mode/best.pt refused')
    run=checkpoint.parent.parent
    if not checkpoint.is_file() or not (run/'run.json').is_file():raise WurError(f'resume checkpoint/provenance missing: {checkpoint}')
    meta=load_json(run/'run.json')
    if meta.get('mode')!=(DEV_MODE if dev_only else 'OFFICIAL') or meta.get('task')!=task:raise WurError('resume mode/task mismatch')
    if meta.get('status') not in ('RUNNING','FAILED','INTERRUPTED'):raise WurError('resume requires an interrupted/failed run, not a completed run')
    if meta.get('binding')!=binding:raise WurError('resume dataset/provenance differs from original run')
    if Path(meta.get('run_dir','')).resolve()!=run:raise WurError('resume run directory mismatch')
    if not 1<=meta.get('config',{}).get('epochs',0)<=100:raise WurError('invalid original epoch budget')
    return checkpoint,meta


def find_resume(task,dev_only,binding,checkpoint=None):
    if checkpoint:return resume_record(checkpoint,task,dev_only,binding)
    base=(DEV_ROOT if dev_only else MODEL_ROOT)/task/'runs'
    candidates=[]
    for path in base.glob('*/run.json'):
        meta=load_json(path)
        if meta.get('status') in ('RUNNING','FAILED','INTERRUPTED'):candidates.append(path)
    if not candidates:raise WurError(f'no interrupted {task} run; start a new run without -Resume')
    latest=max(candidates,key=lambda p:load_json(p).get('created_utc',''))
    return resume_record(latest.parent/'weights/last.pt',task,dev_only,binding)


def preflight(a,tasks):
    root=a.dataset.resolve();policy=load_json(POLICY)
    if a.dev_only:verify_binding(root,policy)
    validation=validate_derivative(root)  # always all tasks, all geometry/labels/hashes
    if not validation.get('format_valid') or validation.get('errors'):
        raise WurError('dataset FAIL: '+str(validation.get('errors',[])[:5]))
    manifest=load_json(root/'manifest.json')
    if a.dev_only and dict(Counter(s['task'] for s in manifest['samples']))!=policy['expected_samples']:
        raise WurError('DEV_ONLY sample counts differ from the audited derivative')
    raw=Path(manifest['source_root']).parent
    raw_manifest=verify_source(raw)  # every pinned raw file, not only selected images
    grouping_root=Path(manifest.get('curation',{}).get('candidate_root',root)).resolve()
    if manifest.get('curation') and sha256(grouping_root/'manifest.json')!=manifest['curation']['candidate_manifest_sha256']:
        raise WurError('original candidate manifest changed')
    verify_splits(manifest,load_json(grouping_root/'splits.json'),load_json(grouping_root/'duplicates.json'))
    counts={}
    for task in tasks:
        samples=[s for s in manifest['samples'] if s['task']==task]
        counts[task]=dict(Counter(s['split'] for s in samples))
        if any(not counts[task].get(split) for split in ('train','val','test')):raise WurError(f'{task}: empty split')
        for split in ('train','val','test'):
            classes={ann['class_id'] if task=='detect' else 0 for s in samples if s['split']==split for ann in s['annotations']}
            if classes!=set(range(len(TASKS[task]['names']))):raise WurError(f'{task}/{split}: missing class support')
        if not a.dev_only:
            assert_task_ready(manifest,task)
            for file,key in (('reviews.json','reviews_sha256'),('split_review.json','split_review_sha256')):
                if sha256(root/file)!=manifest['curation'].get(key):raise WurError('review provenance hash mismatch')
        weights=a.weights or PRETRAIN[task]
        if not a.resume:
            weights=Path(weights).resolve()
            expected=policy['pretrained'][task]
            if not weights.is_file() or sha256(weights)!=expected['sha256']:raise WurError(f'pretrained missing/checksum mismatch: {weights}; downloads disabled')
    binding={'dataset_root':str(root),'dataset_manifest_sha256':sha256(root/'manifest.json'),
             'source_manifest_sha256':manifest['source_manifest_sha256'],
             'splits_sha256':sha256(grouping_root/'splits.json'),'duplicates_sha256':sha256(grouping_root/'duplicates.json'),
             'yaml_sha256':{task:sha256(root/task/'data.yaml') for task in ORDER},
             'taxonomy':{task:TASKS[task]['names'] for task in ORDER},'keypoint_order':KEYPOINTS}
    resume=None
    if a.resume:
        checkpoint,meta=find_resume(tasks[0],a.dev_only,binding,a.checkpoint)
        if a.imgsz!=meta['config']['imgsz']:raise WurError('resume image size must match original run')
        resume={'checkpoint':str(checkpoint),'record':meta}
    return {'status':'PASS','mode':DEV_MODE if a.dev_only else 'OFFICIAL','metrics_status':'PROVISIONAL' if a.dev_only else 'REVIEWED',
            'benchmark_status':'UNKNOWN' if a.dev_only else manifest.get('benchmark_status','UNKNOWN'),
            'scene_independence':manifest['scene_independence'],'official_training_status':manifest.get('training_status','NOT_READY'),
            'counts':counts,'raw_files_verified':len(raw_manifest['files']),'binding':binding,'environment':environment(a.device),
            'resume':resume,'training_started':False,'cut_readiness_allowed':False}


def publish_metrics(run,dev_only):
    """Keep native CSV and supply prominently labelled JSON/CSV/plot copies."""
    run=Path(run);status='PROVISIONAL' if dev_only else 'REVIEWED';rows=[]
    if (run/'results.csv').is_file():
        with (run/'results.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        if rows:
            with (run/f'metrics_{status}.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['mode','metrics_status']+list(rows[0]))
                writer.writeheader();writer.writerows(dict(row,mode=DEV_MODE if dev_only else 'OFFICIAL',metrics_status=status) for row in rows)
    write_json(run/'metrics.json',{'mode':DEV_MODE if dev_only else 'OFFICIAL','metrics_status':status,
        'benchmark_status':'UNKNOWN' if dev_only else 'SEE_DATASET_PROVENANCE','cut_readiness_allowed':False,
        'native_metrics':'results.csv','epochs_recorded':len(rows),'latest':rows[-1] if rows else None})
    if dev_only:
        from PIL import Image,ImageDraw
        for source in run.glob('*.png'):
            if source.name.startswith('PROVISIONAL_'):continue
            with Image.open(source) as image:
                image=image.convert('RGB');draw=ImageDraw.Draw(image);draw.rectangle((0,0,image.width,30),fill='black')
                draw.text((4,6),'PROVISIONAL | EXPERIMENTAL_UNREVIEWED',fill='yellow')
                image.save(run/('PROVISIONAL_'+source.name))


@contextlib.contextmanager
def run_log(run,logger=None):
    # Initialize LOGGER before binding the per-run stream, then restore a live console.
    if logger is None:
        # Ultralytics reads AUTOINSTALL at import time, before yolo_class configures SETTINGS.
        os.environ['YOLO_AUTOINSTALL']='false'
        os.environ['WANDB_MODE']='disabled'
        os.environ.pop('ULTRALYTICS_API_KEY',None)
        from ultralytics.utils import LOGGER
        logger=LOGGER
    path=run/f'console-{datetime.now():%Y%m%d-%H%M%S-%f}.log'
    with path.open('x',encoding='utf-8') as stream,contextlib.redirect_stdout(Tee(sys.stdout,stream)),contextlib.redirect_stderr(Tee(sys.stderr,stream)):
        handlers=[]
        for handler in logger.handlers:
            if isinstance(handler,logging.StreamHandler) and not isinstance(handler,logging.FileHandler):
                original=handler.stream
                while isinstance(original,Tee):original=original.streams[0]
                handlers.append((handler,original));handler.setStream(sys.stdout)
        try:
            print(f'Local log: {path}',flush=True);yield
        except BaseException:
            import traceback
            traceback.print_exc();raise
        finally:
            for handler,original in handlers:handler.setStream(original)


def training_settings(task,a,run,epochs):
    settings={'data':str(a.dataset.resolve()/task/'data.yaml'),'device':a.device,
        'project':str(run.parent),'name':run.name,'exist_ok':True,
        'workers':0,'seed':42,'deterministic':True,'save':True,'save_period':1,
        'plots':True,'patience':30,'amp':False,'cache':False,'epochs':epochs,'batch':a.batch,'imgsz':a.imgsz}
    if TASKS[task]['pose']:settings.update(fliplr=0.,flipud=0.)
    return settings


def execute_task(task,a,evidence):
    # Recheck every byte immediately before each sequential task. Never reuse cached validation.
    current=preflight(a,[task])
    if current['binding']!=evidence['binding']:raise WurError('dataset changed after sequence preflight')
    if a.resume:
        runmeta=current['resume']['record'];weights=Path(current['resume']['checkpoint']);run=Path(runmeta['run_dir'])
        epochs=runmeta['config']['epochs'];runmeta.setdefault('resumptions',[]).append({'utc':utc(),'device':a.device,'batch':a.batch})
    else:
        base=(DEV_ROOT if a.dev_only else MODEL_ROOT)/task/'runs'
        name=f'{DEV_MODE if a.dev_only else "OFFICIAL"}-{datetime.now():%Y%m%d-%H%M%S-%f}-{uuid4().hex[:6]}'
        run=base/name;run.mkdir(parents=True,exist_ok=False);weights=(a.weights or PRETRAIN[task]).resolve();epochs=a.epochs
        runmeta={'schema':'wur_run_v1','created_utc':utc(),'task':task,'mode':evidence['mode'],
            'metrics_status':evidence['metrics_status'],'benchmark_status':evidence['benchmark_status'],
            'scene_independence':evidence['scene_independence'],'cut_readiness_allowed':False,
            'run_dir':str(run.resolve()),'binding':evidence['binding'],'environment':evidence['environment'],
            'initial_weights':str(weights),'initial_weights_sha256':sha256(weights),
            'config':{'epochs':epochs,'batch':a.batch,'imgsz':a.imgsz,'workers':0,'patience':30,'seed':42,'device':a.device}}
    runmeta.update(status='RUNNING',updated_utc=utc());write_json(run/'run.json',runmeta)
    (run/'EXPERIMENT_STATUS.txt').write_text(f'{evidence["mode"]}\nMetrics: {evidence["metrics_status"]}\nBenchmark: {evidence["benchmark_status"]}\nNo field-performance or cutting authorization.\nNative results.csv/plots inherit this status. Use labelled metrics and PROVISIONAL plot copies.\n',encoding='utf-8')
    try:
        with run_log(run):
            print(json.dumps(current,indent=2),flush=True)
            model=yolo_class()(str(weights))
            if a.resume:
                check_model(model,task)
                ckpt=model.ckpt;args=ckpt.get('train_args',{})
                if Path(args.get('data','')).resolve()!=a.dataset.resolve()/task/'data.yaml':raise WurError('checkpoint dataset mismatch')
                if Path(args.get('save_dir','')).resolve()!=run.resolve():raise WurError('checkpoint run directory mismatch')
                if ckpt.get('optimizer') is None or ckpt.get('epoch',-1)<0:raise WurError('checkpoint is finalized, not resumable')
                if int(args.get('epochs',0))!=epochs:raise WurError('checkpoint epoch budget mismatch')
            elif model.task!=('pose' if TASKS[task]['pose'] else 'detect'):raise WurError('pretrained task mismatch')
            settings=training_settings(task,a,run,epochs)
            if a.resume:settings['resume']=str(weights)
            model.add_callback('on_fit_epoch_end',lambda trainer:publish_metrics(run,a.dev_only))
            with fresh_label_scan():
                model.train(**settings)  # Only user-started execution reaches this line; never called by tests.
            publish_metrics(run,a.dev_only)
        runmeta.update(status='COMPLETED',updated_utc=utc());write_json(run/'run.json',runmeta)
    except BaseException as exc:
        runmeta.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',updated_utc=utc(),error=str(exc))
        write_json(run/'run.json',runmeta);raise
    print(f'{task}: {run}',flush=True)


def execute_sequence(tasks,a,evidence):
    for task in tasks:execute_task(task,a,evidence)  # exception stops the sequence


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=(*ORDER,'all'),default='detect');p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--epochs',type=int,choices=range(1,101),default=100,metavar='1..100')
    p.add_argument('--batch',type=int,default=4);p.add_argument('--imgsz',type=int,default=640);p.add_argument('--device',default='0')
    p.add_argument('--dev-only',action='store_true');p.add_argument('--check-only','--dry-run',dest='check_only',action='store_true')
    p.add_argument('--resume',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--weights',type=Path)
    p.add_argument('--report-dir',type=Path,default=REPORT_ROOT,help='local preflight receipts/logs directory')
    return p


def main(argv=None):
    p=parser();a=p.parse_args(argv)
    if a.batch<1 or a.imgsz<32 or a.imgsz%32:p.error('batch must be positive; imgsz must be a positive multiple of 32')
    if a.resume and a.task=='all':p.error('-Resume requires one task; resume it first, then start remaining tasks explicitly')
    if a.checkpoint and not a.resume:p.error('--checkpoint requires --resume')
    if a.weights and (a.resume or a.task=='all'):p.error('--weights requires a single fresh task')
    tasks=list(ORDER) if a.task=='all' else [a.task]
    try:
        with local_log('check-only' if a.check_only else 'train-command',a.task,a.report_dir/'logs'),TrainingLock():
            print('WUR preflight: checking all dataset hashes/geometry/labels/splits and local environment...',flush=True)
            evidence=preflight(a,tasks);print(json.dumps(evidence,indent=2),flush=True)
            if a.check_only:
                receipt=a.report_dir/f'wur-full-checkonly-{datetime.now():%Y%m%d-%H%M%S-%f}.json'
                write_json(receipt,evidence);print(f'CheckOnly receipt: {receipt}',flush=True)
                print('CHECK_ONLY / DRY RUN: no model loaded, no download and no training.');return 0
            execute_sequence(tasks,a,evidence)
        return 0
    except (WurError,OSError,ValueError,KeyError,ImportError) as exc:p.exit(2,f'FAIL: {exc}\n')


def single_main(task,argv=None):
    # Preserve old --resume PATH syntax; the full launcher uses --resume --checkpoint PATH.
    args=list(sys.argv[1:] if argv is None else argv)
    if '--resume' in args:
        i=args.index('--resume')
        if i+1<len(args) and not args[i+1].startswith('--'):args.insert(i+1,'--checkpoint')
    return main(['--task',task]+args)


if __name__=='__main__':raise SystemExit(main())
