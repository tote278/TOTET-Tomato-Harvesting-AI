import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from annotation_schema import AnnotationError, validate_annotation
from pedicel_association import associate_pedicel


def record():
    return {
        "schema_version": "1.0",
        "source": {"dataset_id": "fixture", "version": "1", "image_id": "img-1", "image_path": "image.jpg", "source_split": "train"},
        "image": {"width": 100, "height": 80, "sha256": "a" * 64, "annotation_coverage": "unknown", "sequence_group": None},
        "fruits": [{"fruit_id": "f1", "source_category": "tomato", "bbox_xywh_px": [10, 10, 30, 30],
                    "shape": "unknown", "ripeness": "unknown", "occlusion": "unknown", "mask_polygons_px": []}],
        "structures": [
            {"part_id": "p1", "part_type": "peduncle", "source_category": "6kp_peduncle", "keypoints": [], "mask_polygons_px": []},
            {"part_id": "p2", "part_type": "petiole", "source_category": "6kp_petiole", "keypoints": [], "mask_polygons_px": []},
            {"part_id": "p3", "part_type": "pedicel", "source_category": "manual", "keypoints": [], "mask_polygons_px": []},
        ],
        "associations": [], "cut_candidates": [],
    }


class AnnotationTests(unittest.TestCase):
    def test_unknown_fruit_shape_ripeness_and_association_are_valid_unknowns(self):
        self.assertTrue(validate_annotation(record()))

    def test_all_plant_parts_remain_distinct(self):
        self.assertTrue(validate_annotation(record()))
        self.assertNotEqual("pedicel", record()["structures"][0]["part_type"])

    def test_bbox_outside_image_is_rejected(self):
        item = record()
        item["fruits"][0]["bbox_xywh_px"] = [95, 5, 20, 10]
        with self.assertRaisesRegex(AnnotationError, "bbox"):
            validate_annotation(item)

    def test_labeled_keypoint_requires_pixel_coordinates(self):
        item = record()
        item["structures"][2]["keypoints"] = [{"name": "fruit_attachment", "x_px": None, "y_px": None, "visibility": "visible"}]
        with self.assertRaisesRegex(AnnotationError, "keypoint"):
            validate_annotation(item)

    def test_attachment_and_cut_candidate_are_separate_and_require_review(self):
        item = record()
        item["associations"] = [{"fruit_id": "f1", "pedicel_id": "p3", "status": "verified", "reviewer": "human", "evidence": ["visible continuous pedicel"]}]
        item["cut_candidates"] = [{"fruit_id": "f1", "pedicel_id": "p3", "x_px": 22, "y_px": 15, "reviewer": "human", "geometry_basis": "visible midline segment", "evidence": ["manually reviewed"]}]
        self.assertTrue(validate_annotation(item))
        item["cut_candidates"][0]["reviewer"] = ""
        with self.assertRaisesRegex(AnnotationError, "reviewer"):
            validate_annotation(item)

    def test_nearest_peduncle_or_petiole_never_fills_missing_link(self):
        item = record()
        self.assertEqual(associate_pedicel(item, "f1", "p1").status, "PEDICEL_AMBIGUOUS")
        self.assertEqual(associate_pedicel(item, "f1", "p2").status, "PEDICEL_AMBIGUOUS")
        self.assertEqual(associate_pedicel(item, "f1", "p3").status, "PEDICEL_AMBIGUOUS")

    def test_only_explicit_reviewed_association_verifies_exact_pedicel(self):
        item = record()
        item["associations"] = [{"fruit_id": "f1", "pedicel_id": "p3", "status": "verified", "reviewer": "human", "evidence": ["continuous pixels"]}]
        self.assertEqual(associate_pedicel(item, "f1", "p3").status, "VERIFIED")
        self.assertEqual(associate_pedicel(item, "f1", "p2").status, "PEDICEL_AMBIGUOUS")

    def test_verified_relationship_with_non_pedicel_is_rejected(self):
        item = record()
        item["associations"] = [{"fruit_id": "f1", "pedicel_id": "p1", "status": "verified", "reviewer": "human", "evidence": ["closest" ]}]
        with self.assertRaisesRegex(AnnotationError, "pedicel"):
            validate_annotation(item)
        self.assertEqual(associate_pedicel(item, "f1", "p1").status, "PEDICEL_AMBIGUOUS")


if __name__ == "__main__":
    unittest.main()
