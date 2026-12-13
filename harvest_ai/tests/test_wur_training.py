"""Training orchestration tests: never construct a model or call its training method."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import wur_training as wt
from wur_dataset import WurError,write_json,sha256


class TrainingControlTests(unittest.TestCase):
    def test_defaults_and_pose_semantics(self):
        a=wt.parser().parse_args(['--dev-only'])
        settings=wt.training_settings('peduncle_pose',a,Path('new-run'),100)
        for key,value in {'epochs':100,'batch':4,'imgsz':640,'device':'0','workers':0,'patience':30,
                          'seed':42,'fliplr':0.,'flipud':0.}.items():self.assertEqual(settings[key],value)

    def test_default_is_official_and_dev_requires_flag(self):
        self.assertFalse(wt.parser().parse_args([]).dev_only)
        self.assertTrue(wt.parser().parse_args(['--dev-only']).dev_only)

    def test_epoch_cap_and_resume_all_rejected(self):
        for args in (['--epochs','101'],['--task','all','--resume']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                wt.main(args)

    def test_check_only_never_reaches_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(wt,'LOCK_PATH',Path(temp)/'lock'),patch.object(wt,'preflight',return_value={'ok':True}) as check,\
                 patch.object(wt,'REPORT_ROOT',Path(temp)/'reports'),\
                 patch.object(wt,'execute_sequence',side_effect=AssertionError('execution forbidden')) as execute,\
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wt.main(['--task','all','--dev-only','--check-only']),0)
                check.assert_called_once();execute.assert_not_called()

    def test_label_caches_are_never_read_or_written(self):
        from types import SimpleNamespace
        calls=[]
        read=lambda *a,**k:calls.append('read')
        write=lambda *a,**k:calls.append('write')
        module=SimpleNamespace(load_dataset_cache_file=read,save_dataset_cache_file=write)
        with wt.fresh_label_scan(module):
            with self.assertRaises(FileNotFoundError):module.load_dataset_cache_file(Path('old.cache'))
            cache={}
            module.save_dataset_cache_file('',Path('new.cache'),cache,'version')
            self.assertEqual(cache['version'],'version')
        self.assertEqual(calls,[])
        self.assertIs(module.load_dataset_cache_file,read);self.assertIs(module.save_dataset_cache_file,write)

    def test_sequential_logs_do_not_keep_closed_streams_or_duplicate_records(self):
        import logging
        logger=logging.Logger('wur-logger-fixture',level=logging.INFO)
        console=io.StringIO();logger.addHandler(logging.StreamHandler(console))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for task in ('detect','peduncle_pose'):
                run=root/task;run.mkdir()
                with wt.run_log(run,logger):
                    logger.info('LOG-'+task);print('STDOUT-'+task);print('STDERR-'+task,file=sys.stderr)
                content=next(run.glob('console-*.log')).read_text()
                self.assertEqual(content.count('LOG-'+task),1)
                self.assertIn('STDOUT-'+task,content);self.assertIn('STDERR-'+task,content)
            logger.info('after-close')
            self.assertIn('after-close',console.getvalue())

    def test_lock_is_exclusive_and_recovers_after_release(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'lock'
            with wt.TrainingLock(path):
                with self.assertRaisesRegex(WurError,'another WUR'):
                    with wt.TrainingLock(path):pass
            with wt.TrainingLock(path):pass

    def test_sequential_order_and_failure_stops_chain(self):
        seen=[]
        def execute(task,*args):
            seen.append(task)
            if task=='peduncle_pose':raise WurError('intentional orchestration fixture')
        with patch.object(wt,'execute_task',side_effect=execute):
            with self.assertRaises(WurError):wt.execute_sequence(['detect','peduncle_pose','petiole_pose'],None,None)
        self.assertEqual(seen,['detect','peduncle_pose'])

    def test_bound_file_tampering_blocks_dev(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'manifest.json').write_text('{}')
            policy={'dataset_root':str(root),'files':{'manifest.json':sha256(root/'manifest.json')}}
            wt.verify_binding(root,policy)
            (root/'manifest.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(WurError,'checksum'):wt.verify_binding(root,policy)

    def test_dev_preflight_checks_real_fixture_then_rejects_changed_label(self):
        from test_wur_integration import synthetic_source
        from wur_dataset import build_derivative,load_json,HARVEST
        with tempfile.TemporaryDirectory(prefix='.dev-gate-test-',dir=HARVEST/'datasets/normalized') as temp:
            root=Path(temp);raw=root/'raw';synthetic_source(raw);candidate=root/'candidate'
            with contextlib.redirect_stdout(io.StringIO()):build_derivative(raw,candidate,preview_count=0,near_distance=0)
            policy=root/'policy.json'
            write_json(policy,{'dataset_root':str(candidate),'files':{'manifest.json':sha256(candidate/'manifest.json')},
                'expected_samples':load_json(candidate/'validation_report.json')['sample_counts'],
                'pretrained':{task:{'sha256':sha256(path)} for task,path in wt.PRETRAIN.items()}})
            a=wt.parser().parse_args(['--dev-only','--check-only','--dataset',str(candidate),'--task','all'])
            with patch.object(wt,'POLICY',policy),patch.object(wt,'environment',return_value={'fixture':True}),\
                 patch.object(wt,'yolo_class',side_effect=AssertionError('model forbidden')):
                result=wt.preflight(a,list(wt.ORDER));self.assertEqual(result['mode'],'EXPERIMENTAL_UNREVIEWED')
                sample=load_json(candidate/'manifest.json')['samples'][0]
                (candidate/sample['label_relpath']).write_text('9 0.5 0.5 0.2 0.2\n')
                with self.assertRaisesRegex(WurError,'dataset FAIL'):wt.preflight(a,list(wt.ORDER))

    def test_duplicate_pair_crossing_splits_rejected_even_different_group_ids(self):
        manifest={'samples':[{'source_image_id':1,'split':'train','group_id':'g1'},
                             {'source_image_id':2,'split':'val','group_id':'g2'}]}
        assignments={'assignments':[{'source_image_id':1,'split':'train','group_id':'g1'},
                                    {'source_image_id':2,'split':'val','group_id':'g2'}]}
        duplicates={'near_duplicate_candidates':[{'image_a':1,'image_b':2}]}
        with self.assertRaisesRegex(WurError,'duplicate leakage'):wt.verify_splits(manifest,assignments,duplicates)
        assignments['assignments'][0]['split']='test'
        with self.assertRaisesRegex(WurError,'assignment'):wt.verify_splits(manifest,assignments,{})

    def test_resume_requires_same_mode_task_dataset_and_unfinished_run(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);run=base/'detect/runs/EXPERIMENTAL_UNREVIEWED-test';(run/'weights').mkdir(parents=True)
            checkpoint=run/'weights/last.pt';checkpoint.write_bytes(b'path fixture only, never loaded')
            evidence={'dataset_manifest_sha256':'abc','dataset_root':'fixture'}
            meta={'task':'detect','mode':'EXPERIMENTAL_UNREVIEWED','status':'INTERRUPTED','binding':evidence,
                  'run_dir':str(run.resolve()),'config':{'epochs':100,'imgsz':640}}
            write_json(run/'run.json',meta)
            with patch.object(wt,'DEV_ROOT',base):
                wt.resume_record(checkpoint,'detect',True,evidence)
                for key,value in (('mode','OFFICIAL'),('task','petiole_pose'),('status','COMPLETED')):
                    bad=dict(meta);bad[key]=value;write_json(run/'run.json',bad)
                    with self.assertRaises(WurError):wt.resume_record(checkpoint,'detect',True,evidence)
                write_json(run/'run.json',meta)
                with self.assertRaisesRegex(WurError,'dataset'):wt.resume_record(checkpoint,'detect',True,{'dataset_manifest_sha256':'other'})

    def test_provisional_metric_csv_json_and_plot_are_labelled(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'results.csv').write_text('epoch,metrics/mAP50(B)\n1,0.3\n')
            Image.new('RGB',(200,100),'white').save(root/'results.png')
            wt.publish_metrics(root,True)
            self.assertIn('PROVISIONAL',(root/'metrics_PROVISIONAL.csv').read_text())
            self.assertIn('EXPERIMENTAL_UNREVIEWED',(root/'metrics.json').read_text())
            self.assertTrue((root/'PROVISIONAL_results.png').is_file())
            self.assertTrue((root/'results.csv').read_text().startswith('epoch,'))

if __name__=='__main__':unittest.main()
