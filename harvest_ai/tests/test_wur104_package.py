from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,hashlib
from harvest_ai.pi_staging.wur.validation104_package import write_no_overwrite

class PackageTests(unittest.TestCase):
    def test_identical_reuse_and_different_bytes_fail_without_overwrite(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'SYNTHETIC.npy';data=b'SYNTHETIC_TEST_ONLY';sha=hashlib.sha256(data).hexdigest()
            self.assertEqual(write_no_overwrite(path,data,sha),'CREATED')
            self.assertEqual(write_no_overwrite(path,data,sha),'REUSED_IDENTICAL')
            with self.assertRaises(ValueError):write_no_overwrite(path,b'wrong',sha)
            different=b'different';ds=hashlib.sha256(different).hexdigest()
            with self.assertRaises(ValueError):write_no_overwrite(path,different,ds)
            self.assertEqual(path.read_bytes(),data)
if __name__=='__main__':unittest.main()
