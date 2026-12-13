"""One-shot WUR data-loader diagnostic. Never creates a model or runs an epoch."""
from __future__ import annotations
import argparse
import os
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['WANDB_MODE']='disabled'

from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml
from wur_dataset import DEFAULT_OUTPUT,TASKS,load_json,sha256,write_json,WurError
from wur_training import (TrainingLock,fresh_label_scan,preflight,parser as training_parser,
                          run_log,utc)


def duplicate_audit(root,manifest):
    """Report the verifier's float32 row equality; preserve every on-disk label."""
    raw=load_json(Path(manifest['source_root'])/'annotations.json')
    source={ann['id']:ann for ann in raw['annotations']}
    cases=[]
    for sample in manifest['samples']:
        path=root/sample['label_relpath'];lines=[line for line in path.read_text().splitlines() if line.strip()]
        rows=np.asarray([line.split() for line in lines],dtype=np.float32)
        _,first,inverse,counts=np.unique(rows,axis=0,return_index=True,return_inverse=True,return_counts=True)
        for group in np.flatnonzero(counts>1):
            indexes=np.flatnonzero(inverse==group).tolist()
            ids=[sample['source_annotation_ids'][i] for i in indexes]
            originals=[source[aid] for aid in ids]
            same_source_box=all(ann['bbox']==originals[0]['bbox'] and ann['category_id']==originals[0]['category_id'] for ann in originals)
            exact_yolo=all(lines[i]==lines[indexes[0]] for i in indexes)
            cases.append({'task':sample['task'],'split':sample['split'],'source_image_id':sample['source_image_id'],
                'sample_id':sample['sample_id'],'source_filename':sample['source_filename'],
                'source_image_path':str(Path(manifest['source_root'])/'images'/sample['source_filename']),
                'derivative_image_path':str(root/sample['image_relpath']),'label_path':str(path),
                'source_annotation_ids':ids,'label_line_numbers':[i+1 for i in indexes],
                'source_annotations':originals,'class_name':sample['annotations'][indexes[0]]['class_name'],
                'source_bboxes_equal':same_source_box,'serialized_yolo_rows_equal':exact_yolo,
                'float32_row':rows[indexes[0]].tolist(),
                'loader_keeps_source_annotation_id':sample['source_annotation_ids'][int(first[group])],
                'runtime_rows_removed':len(indexes)-1,
                'reason':'same source category and bbox; identical YOLO rows' if same_source_box and exact_yolo else 'float32 row collision; needs human investigation',
                'files_modified':False,'human_instance_identity':'UNKNOWN'})
    return cases


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--output',type=Path,required=True,help='new report JSON, must not exist')
    a=p.parse_args(argv);root=a.dataset.resolve();output=a.output.resolve()
    if output.exists():p.error('refusing to overwrite existing smoke evidence')
    if output.is_relative_to(root):p.error('report must stay outside the derivative')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TrainingLock(),run_log(output.parent):
        args=training_parser().parse_args(['--task','all','--dev-only','--check-only','--dataset',str(root)])
        evidence=preflight(args,list(TASKS))  # data checks only, no execution branch
        import ultralytics
        import ultralytics.data.dataset as module
        from ultralytics.cfg import get_cfg
        from ultralytics.data.build import build_dataloader
        manifest=load_json(root/'manifest.json');samples=manifest['samples']
        files={root/s[key] for s in samples for key in ('image_relpath','label_relpath')}
        hashes={str(path):sha256(path) for path in files}
        caches={str(path):sha256(path) for path in root.rglob('*.cache')}
        before_membership={str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
        cases=duplicate_audit(root,manifest)
        results=[];original_scan=module.YOLODataset.cache_labels
        for task,spec in TASKS.items():
            data=yaml.safe_load((root/task/'data.yaml').read_text(encoding='utf-8'))
            data['names']=dict(enumerate(spec['names']));data['nc']=len(spec['names'])
            hyp=get_cfg(overrides={'fliplr':0. if spec['pose'] else .5,'flipud':0.})
            for split in ('train','val','test'):
                metadata=[]
                def capture_scan(dataset,*args,**kwargs):
                    cache=original_scan(dataset,*args,**kwargs)
                    required={'hash','version','msgs','results','labels'}
                    if not required<=cache.keys():raise WurError(f'missing cache metadata: {required-cache.keys()}')
                    if cache['version']!=module.DATASET_CACHE_VERSION:raise WurError('cache version mismatch')
                    metadata.append({'keys':sorted(cache),'version':cache['version'],'results':list(cache['results']),
                        'messages':list(cache['msgs']),'label_records':len(cache['labels'])})
                    return cache
                with fresh_label_scan(),patch.object(module.YOLODataset,'cache_labels',capture_scan):
                    dataset=module.YOLODataset(img_path=str(root/task/'images'/split),data=data,
                        task='pose' if spec['pose'] else 'detect',imgsz=640,batch_size=4,
                        augment=split=='train',hyp=hyp,cache=False,rect=False,prefix=f'{task}/{split}: ')
                    expected=[s for s in samples if s['task']==task and s['split']==split]
                    if len(dataset)!=len(expected) or len(metadata)!=1:raise WurError('loader membership differs from manifest')
                    nf,nm,ne,nc,total=metadata[0]['results']
                    if (nf,nm,ne,nc,total)!=(len(expected),0,0,0,len(expected)):raise WurError('loader scan dropped/missed/corrupted samples')
                    expected_rows=sum(len(s['source_annotation_ids']) for s in expected)
                    known_dedup=sum(c['runtime_rows_removed'] for c in cases if c['task']==task and c['split']==split)
                    actual_rows=sum(len(label['cls']) for label in dataset.labels)
                    if actual_rows!=expected_rows-known_dedup:raise WurError('unexplained label count difference')
                    loader=build_dataloader(dataset,batch=4,workers=0,shuffle=False,pin_memory=False,device='cpu')
                    batch=next(iter(loader))  # one collated CPU batch, no model/optimizer/epoch
                    if tuple(batch['img'].shape)!=(4,3,640,640):raise WurError('unexpected image batch shape')
                    if batch['bboxes'].shape[1]!=4 or batch['cls'].shape[1]!=1:raise WurError('unexpected label batch format')
                    if spec['pose'] and tuple(batch['keypoints'].shape[1:])!=(6,3):raise WurError('unexpected pose shape')
                    result={'task':task,'split':split,'samples':len(dataset),'source_label_rows':expected_rows,
                        'loader_label_rows':actual_rows,'runtime_dedup_rows':known_dedup,'cache_metadata':metadata[0],
                        'image_batch_shape':list(batch['img'].shape),'bbox_shape':list(batch['bboxes'].shape),
                        'keypoint_shape':list(batch['keypoints'].shape) if spec['pose'] else None,'status':'PASS'}
                    results.append(result);print(f'PASS {task}/{split}: {len(dataset)} samples, one batch; metadata {metadata[0]["keys"]}',flush=True)
        if any(sha256(Path(path))!=digest for path,digest in hashes.items()):raise WurError('derivative data changed during smoke')
        if caches!={str(path):sha256(path) for path in root.rglob('*.cache')}:raise WurError('disk caches changed')
        if before_membership!={str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}:raise WurError('derivative file membership changed')
        report={'status':'PASS','observed_utc':utc(),'ultralytics':ultralytics.__version__,'cache_version':module.DATASET_CACHE_VERSION,
            'binding':evidence['binding'],'preflight_status':evidence['status'],'results':results,'duplicate_cases':cases,
            'derivative_unchanged':True,'disk_cache_unchanged':True,'batches_per_split':1,'batch_device':'cpu',
            'model_created':False,'training_started':False,'optimizer_created':False,
            'official_gate_unchanged':True,'scene_independence':'UNKNOWN','metrics_status':'NO_MODEL_METRICS'}
        write_json(output,report);print(f'PASS: {output}',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
