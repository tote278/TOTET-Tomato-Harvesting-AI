"""Offline attribution must not fabricate suppressed candidates or causal evidence."""
import unittest
from harvest_ai.scripts.wur_detect_saved_audit import score_matches,miss_evidence,postfilter_evidence,cap_evidence,best_gt_reference

def pred(cls=2,box=(0,0,20,20),score=.8):
    return {'class_id':cls,'bbox_xyxy_source_px':list(box),'confidence':score}
def truth(cls=2):return {'class_id':cls,'bbox':[0,0,20,20],'id':123}

class DetectSavedAuditTests(unittest.TestCase):
    def test_assignment_is_one_to_one_and_class_aware(self):
        result=score_matches([pred(),pred(),pred(3)],[truth()])
        self.assertEqual(result['aggregate'],{'tp':1,'fp':2,'fn':0})
        self.assertEqual(result['per_class']['peduncle'],{'tp':1,'fp':1,'fn':0})
        self.assertEqual(result['per_class']['petiole'],{'tp':0,'fp':1,'fn':0})

    def test_missing_post_nms_is_unknown_not_confidence_or_quantization(self):
        result=miss_evidence(truth(),[],[pred()],fp32_gt_assigned=True)
        self.assertEqual(result['observation'],'FP32_GT_MATCH_NOT_RETAINED_BY_HEF')
        for key in ('confidence_suppression','nms_suppression','quantization_cause','proposal_cap_cause'):
            self.assertEqual(result[key],'UNKNOWN')

    def test_existing_false_positive_drift_does_not_cause_new_gt_miss(self):
        result=miss_evidence(truth(),[pred(box=(12,0,32,20))],[pred(box=(11,0,31,20))])
        self.assertEqual(result['observation'],'BOTH_RETAINED_BEST_CANDIDATES_BELOW_MATCH_IOU')
        self.assertFalse(result['observed_match_boundary_crossing'])

    def test_localization_boundary_crossing_is_observed_not_quantization_proof(self):
        result=miss_evidence(truth(),[pred(box=(8,0,28,20))],[pred(box=(5,0,25,20))],fp32_gt_assigned=True)
        self.assertTrue(result['observed_match_boundary_crossing'])
        self.assertEqual(result['quantization_cause'],'UNKNOWN')

    def test_lower_saved_floor_is_censored_no_fake_metrics(self):
        result=postfilter_evidence([pred(score=.8),pred(score=.6)],.3,.5,[truth()])
        self.assertFalse(result['complete_for_requested_floor']);self.assertIsNone(result['metrics'])
        result=postfilter_evidence([pred(score=.8),pred(score=.6)],.7,.5,[truth()])
        self.assertTrue(result['complete_for_requested_floor']);self.assertEqual(len(result['visible_retained']),1)

    def test_unsaturated_output_does_not_disprove_internal_cap(self):
        result=cap_evidence([pred()],100,300)
        self.assertFalse(result['observed_output_cap_saturated'])
        self.assertEqual(result['internal_pre_nms_truncation'],'UNKNOWN')

    def test_empty_gt_set_is_not_a_measured_zero_iou(self):
        result=best_gt_reference(pred(3),[truth(2)])
        self.assertEqual(result['same_class_gt_count'],0)
        self.assertIsNone(result['max_iou']);self.assertIsNone(result['annotation_id'])
        result=best_gt_reference(pred(3,box=(40,40,60,60)),[truth(3)])
        self.assertEqual(result['same_class_gt_count'],1);self.assertEqual(result['max_iou'],0)

    def test_candidate_assigned_to_other_gt_is_not_a_lost_true_positive(self):
        targets=[truth(),dict(truth(),id=124)];scored=score_matches([pred()],targets)
        missed=targets[scored['unmatched_gt_indices'][0]]
        result=miss_evidence(missed,[],[pred()],fp32_gt_assigned=False)
        self.assertEqual(result['observation'],'QUALIFYING_FP32_CANDIDATE_NOT_ASSIGNED_TO_THIS_GT')

if __name__=='__main__':unittest.main()
