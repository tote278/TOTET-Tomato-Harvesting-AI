"""Exercise real future Hailo control flow with mocked SDK/runtime, temp files only."""
import unittest,json,hashlib,types,sys,copy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from harvest_ai.pi_staging.wur import validation104_run as worker
from harvest_ai.pi_staging.wur import validation104_checkpoint as checkpoint
from harvest_ai.pi_staging.wur import nms_override as helper

class WorkerMockTests(unittest.TestCase):
    def plan(self):
        project=Path(__file__).resolve().parents[2]
        path=project/'harvest_ai/reports/WUR-REPEAT-20261101-050016-ccc21a/validation104_execution_plan.json'
        plan=json.loads(path.read_text());plan['technical_readiness']={'status':'PASS','reason':'SYNTHETIC_MOCK_ONLY'};plan['full104_run_authorized']=True
        return plan

    def prepare(self,base,plan):
        home=base/'SYNTHETIC_PI';root=home/'totet_yolo_staging/wur_structural'/plan['artifact_run_id'];root.mkdir(parents=True)
        output=root/'reports/SYNTHETIC_RUN';output.mkdir(parents=True);(output/'results').mkdir();(output/'plan.json').write_text(json.dumps(plan))
        pending=(plan['jobs'][-1]['arm'],plan['jobs'][-1]['image_id'])
        for job in plan['jobs'][:-1]:
            arm,ident=job['arm'],job['image_id'];m=next(m for m in plan['members'] if m['image_id']==ident)
            worker.reserve_job(output,arm,ident,{'input_sha256':m['expected_npy_input_sha256'],'requested_score':plan['scores'][arm],
                'plan_sha256':checkpoint.plan_digest(plan),'hef_sha256':plan['hef_sha256'],'iou':plan['iou']})
            folder=output/'results'/f'{arm}-image{ident}';folder.mkdir();raw=folder/'raw.npz';raw.write_bytes(b'SYNTHETIC_TEST_RAW')
            record={'arm':arm,'image_id':ident,'raw_file':raw.relative_to(output).as_posix(),'raw_sha256':checkpoint.sha(raw),
                'input_sha256':m['expected_npy_input_sha256'],'detections':[],'inference_source':'SYNTHETIC_TEST_ONLY'}
            (folder/'prediction.json').write_text(json.dumps(record));checkpoint.commit_completed(output,plan,record)
        return home,root,output,pending

    def exercise(self,fail=False):
        with TemporaryDirectory() as temp:
            plan=self.plan();home,root,output,pending=self.prepare(Path(temp),plan);events=[]
            expected={str(root/k):v for k,v in plan['bindings'].items()};expected.update(plan['external_bindings'])
            for m in plan['members']:
                if m['image_id'] not in plan['reused_ids']:expected[str(root/m['future_input_file'])]=m['expected_npy_input_sha256']
            for entries in plan['reused'].values():
                for r in entries:expected[str(root/r['raw_file'])]=r['raw_sha256']
            original_sha=worker.sha
            sha=lambda p:expected.get(str(p),original_sha(p) if Path(p).exists() else 'MISSING')
            class Candidate:
                def __init__(self,*args):self.pipeline=self
                def __enter__(self):events.append('enter');return self
                def set_nms_score_threshold(self,t):events.append(('score',t))
                def set_nms_iou_threshold(self,t):events.append(('iou',t))
                def infer(self,x):
                    events.append('infer')
                    if fail:raise ValueError('ORIGINAL_INFER_FAILURE')
                    return {'nms':[[np.empty((0,5),np.float64) for _ in range(4)]]},{'infer_ms':1,'npu_ms':1}
                def __exit__(self,*args):
                    events.append('exit')
                    if fail:raise RuntimeError('CLEANUP_FAILURE')
            sdk=types.ModuleType('hailo_platform')
            sdk.FormatOrder=types.SimpleNamespace(HAILO_NMS_BY_CLASS='NMS')
            sdk.HEF=lambda *args:types.SimpleNamespace(get_input_vstream_infos=lambda:[types.SimpleNamespace(name='input',shape=(640,640,3))],
                get_output_vstream_infos=lambda:[types.SimpleNamespace(name='nms',format=types.SimpleNamespace(order='NMS'),nms_shape=types.SimpleNamespace(number_of_classes=4))])
            runtime=types.ModuleType('deploy.pi.runtime');runtime.CandidateInference=Candidate;runtime.open_hailo_users=lambda:[]
            runner=types.ModuleType('wur.runner');runner.inside=lambda r,p:r/p;runner.ensure_free=lambda:events.append('FREE')
            post=types.ModuleType('postprocess');post.Letterbox=lambda **kwargs:kwargs;post.parse_nms_by_class=lambda *args:[]
            modules={'hailo_platform':sdk,'deploy.pi.runtime':runtime,'wur.runner':runner,'nms_override':helper,'postprocess':post}
            with patch.object(Path,'home',return_value=home),patch.object(worker,'sha',side_effect=sha),patch.object(worker.os,'access',return_value=True),patch.object(worker.importlib.metadata,'version',return_value='4.24.0'),patch.object(worker.np,'load',return_value=np.zeros((640,640,3),np.uint8)),patch.dict(sys.modules,modules):
                if fail:
                    with self.assertRaisesRegex(ValueError,'ORIGINAL_INFER_FAILURE'):worker.execute(plan,root,output,resume=True)
                else:worker.execute(plan,root,output,resume=True)
            self.assertEqual(events.count('infer'),1);self.assertEqual(events.count('enter'),1);self.assertEqual(events.count('exit'),1)
            if fail:
                failure=json.loads(next(output.glob('failure-*.json')).read_text());self.assertEqual(failure['error'],'ORIGINAL_INFER_FAILURE');self.assertEqual(failure['cleanup_error'],'CLEANUP_FAILURE')
                state=checkpoint.reconcile(output,plan);self.assertEqual(len(state['completed']),195);self.assertEqual(state['blocked'][0]['job'],list(pending))
            else:
                self.assertEqual(events[-5:],[('score',.3),('iou',.7),'infer','exit','FREE'])
                self.assertEqual(len(checkpoint.reconcile(output,plan)['completed']),196)

    def test_mock_resume_195_passes_runs_only_one_missing_job(self):self.exercise()
    def test_mock_infer_and_cleanup_failures_preserve_original_and_block_retry(self):self.exercise(fail=True)

    def test_unauthorized_plan_never_allocates(self):
        plan=self.plan();plan['full104_run_authorized']=False
        with patch.dict(sys.modules,{'hailo_platform':None}),self.assertRaisesRegex(RuntimeError,'NOT_AUTHORIZED'):
            worker.execute(plan,Path('/unused'),Path('/unused/output'))

    def test_unapproved_diagnostic_addendum_never_authorizes_run(self):
        plan=self.plan();plan['diagnostic_addendum_required']=True
        plan['diagnostic_addendum']={'status':'PROPOSED_UNAPPROVED','sha256':'a'*64,'approval':None}
        self.assertFalse(worker.check_plan(plan)['execute_allowed'])
        with patch.dict(sys.modules,{'hailo_platform':None}),self.assertRaisesRegex(RuntimeError,'ADDENDUM'):
            worker.execute(plan,Path('/unused'),Path('/unused/output'))

    def test_approval_metadata_without_real_artifacts_is_not_approval(self):
        plan=self.plan();plan['diagnostic_addendum_required']=True
        plan['diagnostic_addendum']={'file':'addendum.json','status':'APPROVED_EXTERNALLY','sha256':'a'*64,
            'approval':{'reviewer':'SYNTHETIC_ONLY','timestamp_utc':'2026-01-01T00:00:00Z','addendum_sha256':'a'*64,
                'approval_artifact_file':'approval.json','approval_artifact_sha256':'b'*64}}
        self.assertFalse(worker.check_plan(plan)['execute_allowed'])
        with TemporaryDirectory() as tmp:self.assertFalse(worker.verify_diagnostic_approval(plan,Path(tmp))[0])

if __name__=='__main__':unittest.main()
