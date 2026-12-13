import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_public_data import audit_yolo_archive


class PublicDataAuditTests(unittest.TestCase):
    def test_pose_visibility_codes_are_not_treated_as_normalized_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images/train").mkdir(parents=True)
            (root / "labels/train").mkdir(parents=True)
            (root / "images/train/img (1).jpg").write_bytes(b"fixture")
            (root / "labels/train/img (1).txt").write_text("0 0.5 0.5 0.2 0.2 0.5 0.4 2\n", encoding="utf-8")
            result = audit_yolo_archive(root, "pose")
            self.assertEqual(result["splits_preserved"]["train"]["malformed_row_count"], 0)
            self.assertEqual(result["splits_preserved"]["train"]["keypoint_visibility_counts_0_1_2"], {2: 1})
            self.assertIsNone(result["source_class_names"])


if __name__ == "__main__":
    unittest.main()
