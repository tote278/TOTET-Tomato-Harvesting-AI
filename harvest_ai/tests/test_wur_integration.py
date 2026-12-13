"""Synthetic pipeline tests only. No fixture is used to train or claim learning."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_dataset import (HARVEST,COMMIT,CATEGORIES,KEYPOINTS,SKELETONS,build_derivative,sha256,
    write_json,load_json,validate_derivative,WurError)
from curate_wur import curate
from wur_runtime import assert_task_ready,check_dataset,train_main


def synthetic_source(root):
    snapshot=root/'snapshot';(snapshot/'images').mkdir(parents=True)
    categories=[{'id':10+i,'name':name,**({'keypoints':KEYPOINTS[name],'skeleton':SKELETONS[name]} if name in KEYPOINTS else {})} for i,name in enumerate(CATEGORIES)]
    images=[];annotations=[]
    for i in range(6):
        filename=f'synthetic_{i}.png';Image.fromarray(np.random.default_rng(i).integers(0,255,(48,64,3),dtype=np.uint8)).save(snapshot/'images'/filename)
        images.append({'id':i+1,'file_name':filename,'width':64,'height':48})
        for j in range(4):
            box=[[2,2,8,8],[20,0,3,40],[9,10,20,15],[32,10,20,15]][j]
            ann={'id':i*4+j+1,'image_id':i+1,'category_id':10+j,'bbox':box,'iscrowd':0}
            if j>=2:
                left=box[0];ann['keypoints']=[value for n in range(6) for value in (left+2+n*2,12+n,2)]
            annotations.append(ann)
    write_json(snapshot/'annotations.json',{'images':images,'annotations':annotations,'categories':categories})
    files=[{'path':p.relative_to(snapshot).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in snapshot.rglob('*') if p.is_file()]
    write_json(root/'source_manifest.json',{'version':COMMIT,'files':files})


class WurPipelineIntegrationTests(unittest.TestCase):
    def test_prepare_review_curate_dryrun_tamper_and_source_preservation(self):
        scope=HARVEST/'datasets/normalized';scope.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.wur-test-',dir=scope) as temp:
            root=Path(temp);raw=root/'synthetic_raw';synthetic_source(raw);before=sha256(raw/'snapshot/annotations.json')
            candidate=root/'candidate'
            with contextlib.redirect_stdout(io.StringIO()):stats=build_derivative(raw,candidate,preview_count=2,near_distance=0)
            self.assertEqual(stats['valid_annotated_images'],6)
            self.assertEqual(sha256(raw/'snapshot/annotations.json'),before)
            self.assertTrue(validate_derivative(candidate)['format_valid'])
            with self.assertRaisesRegex(WurError,'existing derivative'):build_derivative(raw,candidate)
            with patch('wur_runtime.yolo_class',side_effect=AssertionError('no model may be constructed')):
                with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()),self.assertRaises(SystemExit) as caught:
                    train_main('detect',['--dataset',str(candidate)])
                self.assertEqual(caught.exception.code,2)
            manifest=load_json(candidate/'manifest.json')
            reviews=root/'reviews.json';split_review=root/'split_review.json'
            write_json(reviews,{'schema':'wur_review_decisions_v1','derivative_manifest_sha256':sha256(candidate/'manifest.json'),
                'decisions':[{'sample_id':s['sample_id'],'status':'REVIEWED','coverage_complete':True,'annotations_verified':True,
                    'reviewer':'synthetic fixture only','reviewed_utc':'test','notes':'not real world evidence'} for s in manifest['samples']]})
            group_ids={s['group_id'] for s in manifest['samples']}
            write_json(split_review,{'status':'VERIFIED','scene_independence':'VERIFIED','reviewer':'synthetic fixture only','reviewed_utc':'test',
                'cross_group_independence_evidence':['synthetic random images, testing gate mechanics only'],
                'group_evidence':{g:{'status':'VERIFIED','evidence':['synthetic fixture']} for g in group_ids}})
            curated=root/'curated';result=curate(candidate,reviews,split_review,curated)
            self.assertTrue(all(r['status']=='READY_FOR_TRAINING' for r in result.values()))
            curated_manifest=load_json(curated/'manifest.json');assert_task_ready(curated_manifest,'detect')
            script=HARVEST/'scripts/train_wur_detect.py'
            command=subprocess.run([sys.executable,str(script),'--dataset',str(curated),'--dry-run',
                                    '--report-dir',str(root/'fixture-reports')],capture_output=True,text=True,check=True)
            self.assertIn('no model loaded',command.stdout)
            sample=curated_manifest['samples'][0];(curated/sample['label_relpath']).write_text('9 0.5 0.5 0.2 0.2\n')
            with self.assertRaisesRegex(WurError,'format/hash'):check_dataset(curated,'detect',require_ready=True)

if __name__=='__main__':unittest.main()
