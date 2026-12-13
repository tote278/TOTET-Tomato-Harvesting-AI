"""Mocked stream/outputs only. No device, model or runtime setters on hardware."""
import unittest
import numpy as np
from harvest_ai.pi_staging.wur.nms_override import apply_override,behavior_evidence,validate_plan,capture_output,verify_replay

def groups(score=.4):
    return [[np.array([[.1,.2,.3,.4,score]],np.float32),np.empty((0,5),np.float32),np.empty((0,5),np.float32),np.empty((0,5),np.float32)]]

class NmsOverrideTests(unittest.TestCase):
    def test_setters_after_stream_construct_before_first_infer(self):
        events=['constructed']
        class Pipeline:
            def set_nms_score_threshold(self,t):events.append(('score',t))
            def set_nms_iou_threshold(self,t):events.append(('iou',t));return None
        receipt=apply_override(Pipeline(),.3,.7,inference_count=0)
        events.append('infer')
        self.assertEqual(events,['constructed',('score',.3),('iou',.7),'infer'])
        self.assertEqual(receipt['api_call_status'],'RETURNED_WITHOUT_EXCEPTION')
        self.assertEqual(receipt['behavior_status'],'UNKNOWN_UNTIL_OUTPUT_COMPARISON')
        self.assertIsNone(receipt['calls'][0]['return_value'])

    def test_unsupported_or_late_never_silently_runs(self):
        with self.assertRaisesRegex(RuntimeError,'UNSUPPORTED'):apply_override(object(),.3,.7,inference_count=0)
        class Bad:
            def set_nms_score_threshold(self,t):raise RuntimeError('CPU NMS required')
            def set_nms_iou_threshold(self,t):raise AssertionError('must stop chain')
        with self.assertRaisesRegex(RuntimeError,'CPU NMS'):apply_override(Bad(),.3,.7,inference_count=0)
        with self.assertRaisesRegex(ValueError,'before'):apply_override(Bad(),.3,.7,inference_count=1)

    def test_setter_error_keeps_partial_call_receipt(self):
        class FailedSecond:
            def set_nms_score_threshold(self,t):return None
            def set_nms_iou_threshold(self,t):raise RuntimeError('CPU NMS required')
        try:apply_override(FailedSecond(),.3,.7,inference_count=0)
        except RuntimeError as exc:
            self.assertEqual(exc.receipt['calls'][0]['return_value'],None)
            self.assertEqual(exc.receipt['calls'][1]['error'],'CPU NMS required')
        else:self.fail('setter error must stop before inference')

    def test_nonzero_setter_return_is_not_treated_as_success(self):
        class FailedReturn:
            def set_nms_score_threshold(self,t):return 7
            def set_nms_iou_threshold(self,t):raise AssertionError('must stop')
        with self.assertRaisesRegex(RuntimeError,'unexpected setter return'):apply_override(FailedReturn(),.3,.7,inference_count=0)

    def test_success_return_without_lower_score_is_unknown(self):
        result=behavior_evidence(groups(.8),groups(.8),.3,.5)
        self.assertEqual(result['status'],'UNKNOWN_NO_BEHAVIORAL_EVIDENCE')

    def test_lower_scores_plus_unchanged_high_score_control_prove_behavior(self):
        a=groups(.8);b=groups(.8);b[0][0]=np.concatenate([b[0][0],groups(.4)[0][0]])
        result=behavior_evidence(a,b,.3,.5)
        self.assertEqual(result['status'],'PASS_BEHAVIOR_CHANGED_CONSISTENT_WITH_REQUESTED_FLOOR')
        self.assertTrue(result['high_score_subset_matches_baseline']);self.assertEqual(result['new_lower_score_count'],1)

    def test_changed_high_scores_downgrade_comparability(self):
        b=groups(.81);b[0][0]=np.concatenate([b[0][0],groups(.4)[0][0]])
        result=behavior_evidence(groups(.8),b,.3,.5)
        self.assertEqual(result['status'],'PARTIAL_LOWER_SCORE_OUTPUT_BASELINE_DIFFERS')

    def test_invalid_shape_nan_or_below_requested_floor_rejected(self):
        for bad in ([[np.zeros((1,6),np.float32)]*4],groups(float('nan')),groups(.2)):
            with self.assertRaises(ValueError):behavior_evidence(groups(.8),bad,.3,.5)

    def test_plan_cannot_change_cohort_or_operating_points(self):
        plan={'split':'val','score_a':.5,'score_b':.3,'iou':.7,
            'cases':[{'source_image_id':i,'input_sha256':'a'*64} for i in (123,201,281,316,632,691)]}
        validate_plan(plan)
        for key,value in [('split','test'),('score_b',.2),('iou',.6),('cases',plan['cases'][:-1])]:
            with self.assertRaises(ValueError):validate_plan(dict(plan,**{key:value}))

    def test_invalid_returned_output_is_saved_before_validation(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw.npz';bad=groups(float('nan'))
            metadata=capture_output({'stream':bad},path)
            self.assertTrue(path.is_file());self.assertEqual(metadata['output_names'],['stream'])
            with np.load(path,allow_pickle=False) as saved:self.assertTrue(np.isnan(saved['output0_class0'][0,4]))
            with self.assertRaises(ValueError):behavior_evidence(groups(.8),bad)
            self.assertTrue(path.is_file())

    def test_sdk_empty_float64_groups_are_not_real_float64_tensors(self):
        a=groups(.8);b=groups(.8)
        for cls in range(1,4):a[0][cls]=np.empty((0,5),np.float64);b[0][cls]=np.empty((0,5),np.float64)
        b[0][0]=np.concatenate([b[0][0],groups(.4)[0][0]])
        self.assertEqual(behavior_evidence(a,b)['status'],'PASS_BEHAVIOR_CHANGED_CONSISTENT_WITH_REQUESTED_FLOOR')
        b[0][0]=b[0][0].astype(np.float64)
        with self.assertRaises(ValueError):behavior_evidence(a,b)

    def test_replay_is_bound_to_same_model_input_operating_point_and_raw(self):
        case={'source_image_id':123,'input_sha256':'a'*64}
        previous={'hef_sha256':'b'*64,'score_b':.3,'iou':.7,'cases':[case]}
        api={'api_call_status':'RETURNED_WITHOUT_EXCEPTION','calls':[{'method':'set_nms_score_threshold','requested':.3},{'method':'set_nms_iou_threshold','requested':.7}]}
        verify_replay(previous,case,'b'*64,api,'c'*64,'c'*64)
        for old,current,actual in [(dict(previous,score_b=.5),case,'c'*64),(previous,dict(case,input_sha256='d'*64),'c'*64),(previous,case,'d'*64)]:
            with self.assertRaises(ValueError):verify_replay(old,current,'b'*64,api,actual,'c'*64)

if __name__=='__main__':unittest.main()
