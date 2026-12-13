"""Authorized staging lifecycle regressions; mocked runtime, no real Hailo calls."""
import unittest, json, types, sys, hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from harvest_ai.pi_staging.wur import validation104_run as worker
from harvest_ai.pi_staging.wur import validation104_checkpoint as checkpoint
from harvest_ai.pi_staging.wur import nms_override as helper

class CanaryTests(unittest.TestCase):
    def plan(self):
        root=Path(__file__).resolve().parents[2]
        plan=json.loads((root/'harvest_ai/reports/WUR-REPEAT-20261101-050016-ccc21a/validation104_execution_plan.json').read_text())
        plan.update(full104_run_authorized=True,per_job_session_required=True)
        plan['technical_readiness']={'status':'PASS','reason':'SYNTHETIC_MOCK_ONLY'}
        return plan

    def exercise(self,fail_at=None):
        plan=self.plan();events=[];calls=[]
        with TemporaryDirectory() as temp:
            home=Path(temp)/'SYNTHETIC_PI';root=home/'totet_yolo_staging/wur_structural'/plan['artifact_run_id']
            output=root/'reports/SYNTHETIC_RUN';output.parent.mkdir(parents=True)
            expected={str(root/k):v for k,v in plan['bindings'].items()};expected.update(plan['external_bindings'])
            for m in plan['members']:
                if m['image_id'] not in plan['reused_ids']:expected[str(root/m['future_input_file'])]=m['expected_npy_input_sha256']
            for entries in plan['reused'].values():
                for r in entries:expected[str(root/r['raw_file'])]=r['raw_sha256']
            original_sha=worker.sha
            def sha(p):return expected[str(p)] if str(p) in expected else original_sha(p)
            class Candidate:
                def __init__(self,*args):self.pipeline=self
                def __enter__(self):events.append('ENTER');return self
                def set_nms_score_threshold(self,t):events.append(('score',t))
                def set_nms_iou_threshold(self,t):events.append(('iou',t))
                def infer(self,pixels):
                    markers=list((output/'attempts').glob('*.json'))
                    assert len(markers)==len(calls)+1,'attempt must precede inference'
                    calls.append(len(calls)+1);events.append('INFER')
                    if fail_at=='infer':raise RuntimeError('SYNTHETIC_INFER_FAILURE')
                    return {'nms':[[np.empty((0,5),np.float64) for _ in range(4)]]},{'infer_ms':1,'npu_ms':.5}
                def __exit__(self,*args):
                    events.append('EXIT')
                    if fail_at=='close':raise RuntimeError('SYNTHETIC_CLOSE_FAILURE')
            sdk=types.ModuleType('hailo_platform');sdk.FormatOrder=types.SimpleNamespace(HAILO_NMS_BY_CLASS='NMS')
            sdk.HEF=lambda *a:types.SimpleNamespace(get_input_vstream_infos=lambda:[types.SimpleNamespace(name='input',shape=(640,640,3))],
                get_output_vstream_infos=lambda:[types.SimpleNamespace(name='nms',format=types.SimpleNamespace(order='NMS'),nms_shape=types.SimpleNamespace(number_of_classes=4))])
            runtime=types.ModuleType('deploy.pi.runtime');runtime.CandidateInference=Candidate;runtime.open_hailo_users=lambda:[]
            runner=types.ModuleType('wur.runner');runner.inside=checkpoint.safe;runner.ensure_free=lambda:events.append('FREE')
            post=types.ModuleType('postprocess');post.Letterbox=lambda **kw:kw;post.parse_nms_by_class=lambda *a:[]
            modules={'hailo_platform':sdk,'deploy.pi.runtime':runtime,'wur.runner':runner,'nms_override':helper,'postprocess':post}
            with patch.object(Path,'home',return_value=home),patch.object(worker,'sha',side_effect=sha),patch.object(worker.os,'access',return_value=True),patch.object(worker.importlib.metadata,'version',return_value='4.24.0'),patch.object(worker.np,'load',return_value=np.zeros((640,640,3),np.uint8)),patch.dict(sys.modules,modules),patch('builtins.print'):
                if fail_at:
                    with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_'):worker.execute(plan,root,output,phase='canary')
                    state=checkpoint.reconcile(output,plan)
                    self.assertEqual(len(calls),1);self.assertEqual(state['completed'],[]);self.assertEqual(len(state['blocked']),1)
                    self.assertFalse((output/'canary.json').exists())
                    with self.assertRaisesRegex(RuntimeError,'UNCERTAIN'):worker.execute(plan,root,output,resume=True)
                    self.assertEqual(len(calls),1)
                    return
                worker.execute(plan,root,output,phase='canary')
                state=checkpoint.reconcile(output,plan)
                self.assertEqual(state['completed'],[['A',107],['B',107]])
                self.assertEqual(len(state['pending']),194);self.assertFalse(state['blocked'])
                self.assertEqual(len(calls),2)
                worker.execute(plan,root,output,resume=True)
                self.assertEqual(len(calls),196)
                state=checkpoint.reconcile(output,plan);self.assertEqual(len(state['completed']),196)
                self.assertFalse(state['pending']);self.assertFalse(state['blocked'])
                self.assertEqual(events.count('ENTER'),196);self.assertEqual(events.count('EXIT'),196)
                for i,e in enumerate(events):
                    if e=='ENTER':self.assertEqual(events[i-1],'FREE')
                    if e=='EXIT':self.assertEqual(events[i+1],'FREE')
                # Every completion binds the successful close and setter/raw receipts.
                closed=output/'results/A-image107/closed.json';closed.write_text('{}')
                self.assertTrue(checkpoint.reconcile(output,plan)['blocked'])

    def test_canary_two_then_resume194_no_duplicate_calls_and_closed_sessions(self):self.exercise()
    def test_infer_failure_blocks_retry(self):self.exercise('infer')
    def test_close_failure_keeps_raw_but_never_passes_or_retries(self):self.exercise('close')
    def test_full_execution_requires_canary_before_sdk(self):
        plan=self.plan()
        with TemporaryDirectory() as temp,patch.dict(sys.modules,{'hailo_platform':None}):
            with self.assertRaisesRegex(RuntimeError,'CANARY_REQUIRED'):
                worker.selected_jobs(plan,{'pending':[[j['arm'],j['image_id']] for j in plan['jobs']],'completed':[]},Path(temp),'remaining')
    def test_legacy_plan_cannot_expand_canary_to196(self):
        plan=self.plan();plan.pop('per_job_session_required')
        with TemporaryDirectory() as temp,self.assertRaisesRegex(RuntimeError,'CANARY_REQUIRES_PER_JOB'):
            worker.selected_jobs(plan,{'pending':[[j['arm'],j['image_id']] for j in plan['jobs']],'completed':[]},Path(temp),'canary')
    def test_authorized_release_cannot_reset_budget_with_new_output(self):
        plan=self.plan();plan.update(schema='wur104_authorized_diagnostic_execution_v2',execution_run_id='SYNTHETIC_RELEASE')
        with TemporaryDirectory() as temp:
            root=Path(temp);expected=root/'reports/SYNTHETIC_RELEASE'
            worker.validate_output_location(plan,root,expected)
            with self.assertRaisesRegex(ValueError,'one output journal'):
                worker.validate_output_location(plan,root,root/'reports/SYNTHETIC_RELEASE-retry')

if __name__=='__main__':unittest.main()
