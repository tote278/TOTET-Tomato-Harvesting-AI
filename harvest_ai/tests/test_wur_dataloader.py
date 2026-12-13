"""Installed-Ultralytics loader regression. No model, optimizer or epoch is run."""
import os
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['WANDB_MODE']='disabled'

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_dataset import TASKS,KEYPOINTS
from wur_training import fresh_label_scan


class WurLoaderRegressionTests(unittest.TestCase):
    def test_no_disk_save_preserves_in_memory_cache_contract_and_restores_on_error(self):
        import ultralytics.data.dataset as module
        original_load,original_save=module.load_dataset_cache_file,module.save_dataset_cache_file
        original_scan=module.YOLODataset.cache_labels
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'existing.cache';path.write_bytes(b'existing cache must stay unchanged')
            cache={'hash':'fixture','msgs':[],'results':(1,0,0,0,1),'labels':[{'fixture':True}]}
            with self.assertRaisesRegex(RuntimeError,'fixture exit'):
                with fresh_label_scan():
                    with self.assertRaises(FileNotFoundError):module.load_dataset_cache_file(path)
                    module.save_dataset_cache_file('fixture: ',path,cache,module.DATASET_CACHE_VERSION)
                    self.assertEqual(cache['version'],module.DATASET_CACHE_VERSION)
                    self.assertTrue({'hash','version','msgs','results','labels'}<=cache.keys())
                    self.assertEqual(path.read_bytes(),b'existing cache must stay unchanged')
                    raise RuntimeError('fixture exit')
            self.assertIs(module.load_dataset_cache_file,original_load)
            self.assertIs(module.save_dataset_cache_file,original_save)
            self.assertIs(module.YOLODataset.cache_labels,original_scan)

    def test_detect_and_both_pose_loaders_scan_and_collate_a_batch_without_cache_files(self):
        import torch
        import ultralytics.data.dataset as module
        from ultralytics.cfg import get_cfg
        from ultralytics.data.build import build_dataloader
        original_scan=module.YOLODataset.cache_labels
        for task,spec in TASKS.items():
            with self.subTest(task=task),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);images=root/'images/train';labels=root/'labels/train'
                images.mkdir(parents=True);labels.mkdir(parents=True)
                pose=spec['pose'];row='0 0.5 0.5 0.5 0.5'
                if pose:row+=' '+' '.join(f'{0.35+i*.04:.3f} {0.35+i*.04:.3f} 2' for i in range(6))
                for i in range(2):
                    Image.new('RGB',(64,48),(40+i,80,120)).save(images/f'fixture_{i}.png')
                    (labels/f'fixture_{i}.txt').write_text(row+'\n')
                data={'names':dict(enumerate(spec['names'])),'nc':len(spec['names'])}
                if pose:data.update(kpt_shape=[6,3],flip_idx=list(range(6)),kpt_names={0:KEYPOINTS[spec['source_category']]})
                snapshots=[]
                def inspect_scan(dataset,*args,**kwargs):
                    cache=original_scan(dataset,*args,**kwargs)
                    snapshots.append(dict(cache))
                    return cache
                hyp=get_cfg(overrides={'fliplr':0.,'flipud':0.})
                # A real cache_labels -> get_labels -> collate path; no model factory is used.
                with fresh_label_scan(),patch.object(module.YOLODataset,'cache_labels',inspect_scan):
                    dataset=module.YOLODataset(img_path=str(images),data=data,task='pose' if pose else 'detect',
                        imgsz=64,batch_size=2,augment=True,hyp=hyp,cache=False,rect=False)
                    loader=build_dataloader(dataset,batch=2,workers=0,shuffle=False,device='cpu',pin_memory=False)
                    batch=next(iter(loader))  # one data batch only, no epoch or forward/backward
                    self.assertEqual(tuple(batch['img'].shape),(2,3,64,64))
                    self.assertEqual(batch['bboxes'].shape[1],4)
                    self.assertEqual(batch['cls'].shape[1],1)
                    self.assertEqual(batch['batch_idx'].ndim,1)
                    self.assertTrue(torch.isfinite(batch['bboxes']).all())
                    if pose:self.assertEqual(tuple(batch['keypoints'].shape[1:]),(6,3))
                    self.assertEqual(len(dataset),2)
                    self.assertEqual(len(snapshots),1)
                    self.assertTrue({'hash','version','msgs','results','labels'}<=snapshots[0].keys())
                    self.assertEqual(snapshots[0]['version'],module.DATASET_CACHE_VERSION)
                self.assertEqual(list(root.rglob('*.cache')),[])
                self.assertEqual(list(root.rglob('*.npy')),[])


if __name__=='__main__':unittest.main()
