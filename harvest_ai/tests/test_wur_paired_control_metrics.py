"""Observed paired failures do not establish quantization or annotation truth."""
import unittest,importlib.util

def pred(box,cls=2,score=.8):return {'class_id':cls,'confidence':score,'bbox_xyxy_source_px':box}

class PairedMetricsTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('harvest_ai.scripts.wur_paired_control_metrics'),'missing paired metrics')
        from harvest_ai.scripts import wur_paired_control_metrics
        return wur_paired_control_metrics

    def test_retained_localization_crossing_is_observation_not_quantization_cause(self):
        c=self.api();gt=[{'id':9,'class_id':2,'bbox':[0,0,10,10]}]
        result=c.compare([pred([2,0,12,10])],[pred([4,0,14,10])],gt)
        self.assertEqual(result['GT'][0]['transition'],'REFERENCE_ONLY_MATCH')
        self.assertEqual(result['GT'][0]['failure_observation'],'RETAINED_PAIRED_BOX_CROSSES_GT_IOU_BOUNDARY')
        self.assertEqual(result['GT'][0]['quantization_only_cause'],'UNKNOWN')

    def test_wrong_class_never_matches_even_at_identical_box(self):
        c=self.api();gt=[{'id':9,'class_id':2,'bbox':[0,0,10,10]}]
        result=c.compare([pred([0,0,10,10])],[pred([0,0,10,10],3)],gt)
        self.assertEqual(len(result['pairs']),0)
        self.assertEqual(result['GT'][0]['transition'],'REFERENCE_ONLY_MATCH')

    def test_empty_GT_coverage_candidate_has_null_IoU_and_no_verdict(self):
        c=self.api();result=c.compare([pred([0,0,10,10])],[pred([0,0,10,10])],[])
        self.assertEqual(result['GT'],[])
        self.assertEqual(result['coverage_candidates'][0]['same_class_gt_count'],0)
        self.assertIsNone(result['coverage_candidates'][0]['max_iou'])
        self.assertEqual(result['coverage_candidates'][0]['review_status'],'PROPOSED_UNREVIEWED')
        self.assertEqual(result['coverage_candidates'][0]['physical_visibility'],'UNKNOWN_REQUIRES_REVIEW')

    def test_one_to_one_GT_transition_does_not_double_count_competing_predictions(self):
        c=self.api();gt=[{'id':9,'class_id':2,'bbox':[0,0,10,10]}]
        result=c.compare([pred([0,0,10,10]),pred([0,0,10,10])],[pred([0,0,10,10])],gt)
        self.assertEqual(len(result['GT']),1);self.assertEqual(result['GT'][0]['transition'],'BOTH_MATCH')
        self.assertEqual(result['reference_metrics']['aggregate']['tp'],1)
        self.assertEqual(result['reference_metrics']['aggregate']['fp'],1)

if __name__=='__main__':unittest.main()
