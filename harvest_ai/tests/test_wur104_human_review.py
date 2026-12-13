"""Queue identities and review-only semantics; no models, datasets or hardware."""
import copy
import importlib
import tempfile
import unittest
from pathlib import Path


def fixtures():
    predictions = []
    for point in ('A', 'B'):
        for backend in ('FP32_PT', 'HEF'):
            predictions.append(dict(system=f'{backend}_{point}', image_id='124',
                                    prediction_index='0', class_name='petiole',
                                    score='0.8', bbox_xyxy_source_px='[0,0,10,10]',
                                    assignment='TP' if backend == 'FP32_PT' else 'FP_RELATIVE_TO_PUBLISHED_GT',
                                    annotation_id='21911' if backend == 'FP32_PT' else '',
                                    IoU='0.518' if backend == 'FP32_PT' else '0.498'))
    transition = dict(comparison='HEF_VS_FP32_B', image_id='124', annotation_id='21911',
                      class_id='3', class_name='petiole', GT_bbox_xywh='[0,0,10,10]',
                      transition='REFERENCE_ONLY_MATCH',
                      failure_observation='RETAINED_PAIRED_BOX_CROSSES_GT_IOU_BOUNDARY',
                      reference_prediction_index='0', candidate_prediction_index='',
                      reference_IoU='0.518', candidate_IoU='',
                      reference_best_retained_IoU='0.518', candidate_best_retained_IoU='0.498')
    candidates = [dict(comparison=f'HEF_VS_FP32_{p}', image_id=632, system=f'HEF_{p}',
                       prediction_index=0, class_id=3, class_name='petiole', score=.8,
                       bbox_xyxy_source_px=[1, 2, 3, 4], same_class_gt_count=0,
                       annotation_id=None, max_iou=None, review_status='PROPOSED_UNREVIEWED')
                  for p in ('A', 'B')]
    for p in ('A', 'B'):
        predictions.append(dict(system=f'HEF_{p}', image_id='632', prediction_index='0',
                                class_name='petiole', score='0.8',
                                bbox_xyxy_source_px='[1,2,3,4]', assignment='FP_RELATIVE_TO_PUBLISHED_GT',
                                annotation_id='', IoU=''))
    images = {124: dict(gt=[dict(id=21911, class_id=3, bbox=[0, 0, 10, 10])]),
              632: dict(gt=[])}
    return [transition], predictions, candidates, images


class HumanReviewTests(unittest.TestCase):
    def api(self):
        return importlib.import_module('harvest_ai.scripts.wur104_human_review')

    def test_missing_gt_is_separate_image_case_and_candidates_keep_null_iou(self):
        rows = self.api().make_cases(*fixtures())
        self.assertEqual(len(rows), 4)
        empty = [r for r in rows if r['case_type'] == 'NO_PUBLISHED_STRUCTURAL_GT']
        self.assertEqual([r['image_id'] for r in empty], [632])
        candidates = [r for r in rows if r['case_type'] == 'COVERAGE_CANDIDATE_RECORD']
        self.assertEqual(len(candidates), 2)
        for row in candidates:
            self.assertIsNone(row['annotation_id'])
            self.assertIsNone(row['coverage_candidate']['max_iou'])
            self.assertEqual(row['status'], 'PENDING_REVIEW')
            self.assertNotIn('verdict', row)

    def test_candidate_identity_preserves_backend_point_and_does_not_merge_objects(self):
        rows = self.api().make_cases(*fixtures())
        ids = [r['case_id'] for r in rows]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(any('HEF_A' in i for i in ids))
        self.assertTrue(any('HEF_B' in i for i in ids))

    def test_localization_evidence_does_not_invent_hef_gt_assignment(self):
        row = next(r for r in self.api().make_cases(*fixtures()) if r['annotation_id'] == 21911)
        self.assertIn('BBOX_LOCALIZATION_BOUNDARY', row['tags'])
        self.assertIn('NEAR_IOU_050', row['tags'])
        evidence = row['points']['B']
        self.assertEqual(evidence['FP32']['matched_prediction_index'], 0)
        self.assertIsNone(evidence['HEF']['matched_prediction_index'])
        self.assertEqual(evidence['HEF']['best_same_class']['prediction_index'], 0)
        self.assertAlmostEqual(evidence['HEF']['best_same_class']['iou_to_target'], 1.0)

    def test_named_priority_and_source_records_unchanged(self):
        args = fixtures(); before = copy.deepcopy(args)
        rows = self.api().make_cases(*args)
        self.assertEqual(rows[0]['image_id'], 632)
        self.assertEqual(args, before)

    def test_duplicate_prediction_identity_rejected(self):
        args = fixtures(); args[1].append(copy.deepcopy(args[1][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate prediction'):
            self.api().make_cases(*args)

    def test_candidate_must_bind_to_exact_prediction(self):
        args = fixtures(); args[2][0]['score'] = .7
        with self.assertRaisesRegex(ValueError, 'Candidate.*prediction'):
            self.api().make_cases(*args)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'bundle'; output.mkdir()
            marker = output / 'keep.txt'; marker.write_text('original')
            with self.assertRaises(FileExistsError):
                self.api().reserve_output(output)
            self.assertEqual(marker.read_text(), 'original')

    def test_manifest_csv_json_fields_are_decoded_without_changing_id_order(self):
        self.assertEqual(self.api().json_field('[2573, 2574]'), [2573, 2574])
        self.assertEqual(self.api().json_field([2573, 2574]), [2573, 2574])

    def test_saved_csv_bom_is_not_part_of_first_column_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'saved.csv'
            path.write_text('comparison,image_id\nHEF_VS_FP32_B,124\n', encoding='utf-8-sig')
            self.assertEqual(self.api().read_csv(path)[0]['comparison'], 'HEF_VS_FP32_B')


if __name__ == '__main__':
    unittest.main()
