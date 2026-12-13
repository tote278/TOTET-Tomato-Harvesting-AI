import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_fruit import CLASSES, validate_inputs
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.detector import map_ripeness


class TrainingReadinessTests(unittest.TestCase):
    def test_existing_laboro_labels_map_to_ripeness_without_morphology_claim(self):
        self.assertEqual(map_ripeness("l_fully_ripened"), "ripe")
        with self.assertRaisesRegex(ValueError, "semantic guess"):
            map_ripeness("leaf")

    def test_missing_human_readiness_cannot_start_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            (root / "val").mkdir()
            data = root / "data.yaml"
            data.write_text(yaml.safe_dump({"train": "train", "val": "val", "names": CLASSES}), encoding="utf-8")
            weights = root / "weights.pt"
            weights.write_bytes(b"fixture")
            readiness = root / "readiness.json"
            readiness.write_text(json.dumps({"status": "NOT_READY", "class_names": CLASSES}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicitly certify"):
                validate_inputs(data, readiness, weights, resume=False)

    def test_exact_reviewed_manifest_and_data_classes_validate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            (root / "val").mkdir()
            data = root / "data.yaml"
            data.write_text(yaml.safe_dump({"train": "train", "val": "val", "names": CLASSES}), encoding="utf-8")
            weights = root / "weights.pt"
            weights.write_bytes(b"fixture")
            readiness = root / "readiness.json"
            readiness.write_text(json.dumps({"status": "READY_FOR_TRAINING", "class_names": CLASSES,
                "source_labels_audited": True, "annotation_review_complete": True,
                "split_leakage_checked": True, "reviewer": "test", "reviewed_utc": "test-time",
                "evidence": ["synthetic test fixture"]}), encoding="utf-8")
            self.assertEqual(validate_inputs(data, readiness, weights, resume=False)["names"], CLASSES)

    def test_cli_dry_run_validates_then_exits_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            (root / "val").mkdir()
            data, readiness, weights = root / "data.yaml", root / "readiness.json", root / "weights.pt"
            data.write_text(yaml.safe_dump({"train": "train", "val": "val", "names": CLASSES}), encoding="utf-8")
            readiness.write_text(json.dumps({"status": "READY_FOR_TRAINING", "class_names": CLASSES,
                "source_labels_audited": True, "annotation_review_complete": True,
                "split_leakage_checked": True, "reviewer": "test", "reviewed_utc": "test-time",
                "evidence": ["synthetic test fixture"]}), encoding="utf-8")
            weights.write_bytes(b"fixture")
            script = Path(__file__).resolve().parents[1] / "scripts" / "train_fruit.py"
            result = subprocess.run([sys.executable, str(script), "--data", str(data), "--readiness", str(readiness),
                "--weights", str(weights), "--dry-run"], capture_output=True, text=True, check=True)
            self.assertIn("DRY RUN: no model, checkpoint, or training process created.", result.stdout)


if __name__ == "__main__":
    unittest.main()
