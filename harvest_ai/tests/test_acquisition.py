import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from acquire_public_data import CATALOG, HARVEST_ROOT, destination_path, sha256_file, verify_file


class AcquisitionTests(unittest.TestCase):
    def test_catalog_marks_sources_by_license_task_and_access(self):
        by_id = {source["id"]: source for source in CATALOG}
        self.assertEqual(by_id["mendeley_cherry_v1"]["license"], "CC-BY-4.0")
        self.assertEqual(by_id["wur_tomato_greenhouse"]["version"], "23aaed91f04daf6871b145f25635e08ce9312710")
        self.assertEqual(by_id["4tu_peduncle_3d"]["task_status"], "BLOCKED_PUBLIC_AUTOMATED_ACCESS_403_TIMEOUT")
        self.assertTrue(by_id["science_db_string_tomato"]["excluded_for_training"])
        self.assertEqual(len(by_id["mendeley_cherry_v1"]["files"]), 3)
        self.assertEqual(HARVEST_ROOT.name, "harvest_ai")

    def test_download_path_rejects_escape_and_preserves_new_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "harvest_ai"
            self.assertEqual(destination_path(root, "datasets/raw/x.rar"), root / "datasets/raw/x.rar")
            with self.assertRaises(ValueError):
                destination_path(root, "../best.pt")
            with self.assertRaises(ValueError):
                destination_path(root, "D:/laboro_tomato_little/runs/best.pt")

    def test_sha256_and_size_must_both_match(self):
        content = b"verified public research archive"
        digest = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.bin"
            path.write_bytes(content)
            self.assertEqual(sha256_file(path), digest)
            self.assertEqual(verify_file(path, len(content), digest)["status"], "PASS")
            with self.assertRaises(ValueError):
                verify_file(path, len(content) + 1, digest)
            with self.assertRaises(ValueError):
                verify_file(path, len(content), "0" * 64)

    def test_mismatched_existing_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "existing.bin"
            path.write_bytes(b"do not overwrite")
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                verify_file(path, 2, hashlib.sha256(b"OK").hexdigest())
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
