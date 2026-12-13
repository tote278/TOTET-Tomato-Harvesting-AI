"""Real input/coordinate/NMS contracts; no model training or forward in these tests."""
import unittest,hashlib,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

class FP32ControlTests(unittest.TestCase):
    def api(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec('harvest_ai.scripts.wur_fp32_control'),'missing FP32 control implementation')
        from harvest_ai.scripts import wur_fp32_control as control
        return control

    def test_exact_RGB_bytes_become_BCHW_without_BGR_swap(self):
        c=self.api()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'input.npy';rgb=np.zeros((640,640,3),np.uint8);rgb[5,9]=[255,128,64];np.save(p,rgb)
            x=c.load_input(p,hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(x.shape,(1,3,640,640));self.assertEqual(x.dtype,np.float32)
            np.testing.assert_array_equal(x[0,:,5,9],np.array([1,128/255,64/255],np.float32))
            with self.assertRaisesRegex(ValueError,'SHA'):c.load_input(p,'0'*64)

    def test_input_wrong_dtype_or_shape_is_rejected(self):
        c=self.api()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.npy'
            for a in (np.zeros((640,640,3),np.float32),np.zeros((3,640,640),np.uint8)):
                np.save(p,a)
                with self.assertRaises(ValueError):c.load_input(p,hashlib.sha256(p.read_bytes()).hexdigest())

    def test_raw_invalid_shape_and_nonfinite_never_reach_NMS(self):
        c=self.api()
        for a in (np.zeros((1,8,10),np.float32),np.full((1,8,8400),np.nan,np.float32)):
            with self.assertRaises(ValueError):c.validate_raw(a)

    def test_fixed_PT_ONNX_tolerance_fails_real_disagreement(self):
        c=self.api();a=np.zeros((1,8,8400),np.float32);b=a.copy();b[0,0,1]=.0009
        self.assertTrue(c.parity(a,b)['allclose'])
        b[0,0,1]=.002
        with self.assertRaisesRegex(ValueError,'PARITY'):c.parity(a,b)

    def test_inverse_letterbox_returns_source_pixels_and_clips(self):
        c=self.api();box={'original_hw':[720,1280],'scale_xy':[.5,.5],'pad_xy':[0,140],'input_hw':[640,640]}
        rows=np.array([[100,200,200,300,.8,2],[-5,100,650,700,.4,3]],np.float32)
        result=c.decode_rows(rows,box)
        self.assertEqual(result[0]['bbox_xyxy_source_px'],[200,120,400,320])
        self.assertEqual(result[1]['bbox_xyxy_source_px'],[0,0,1280,720])
        self.assertEqual(result[0]['class_id'],2)

    def test_030_uses_raw_head_and_preserves_multilabel_candidates(self):
        c=self.api();import torch
        from ultralytics.utils.nms import non_max_suppression
        head=np.zeros((1,8,8400),np.float32);head[0,:4,0]=[20,20,10,10]
        head[0,6,0]=.4;head[0,7,0]=.6
        original=head.copy();rows=c.operating_points(head,non_max_suppression,torch)
        self.assertEqual(rows['A'][:,5].tolist(),[3.])
        self.assertEqual(sorted(rows['B'][:,5].tolist()),[2.,3.])
        np.testing.assert_array_equal(head,original)

    def test_empty_raw_yields_no_detections(self):
        c=self.api();import torch
        from ultralytics.utils.nms import non_max_suppression
        result=c.operating_points(np.zeros((1,8,8400),np.float32),non_max_suppression,torch)
        self.assertEqual(result['A'].shape,(0,6));self.assertEqual(result['B'].shape,(0,6))

    def test_foreign_or_changed_frozen_member_blocks_before_forward(self):
        import json,copy
        c=self.api();root=Path(__file__).resolve().parents[2]
        text=(root/'harvest_ai/reports/WUR-DETECT-AUDIT-20261101-040224-31fc2e/validation_plan/paired_validation_104.json').read_bytes().decode('utf-8')
        members=json.loads(text)['members'];c.validate_members(text,members)
        altered=copy.deepcopy(members);altered[0]['expected_npy_input_sha256']='f'*64
        with self.assertRaises(ValueError):c.validate_members(text,altered)
        with self.assertRaises(ValueError):c.validate_members(text,members[:-1])

    def test_artifact_write_is_exclusive_and_persists_failure_evidence(self):
        c=self.api()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'record.json';c.write_json(p,{'status':'ATTEMPT_BEFORE_FP32_FORWARD'})
            before=p.read_bytes()
            with self.assertRaises(FileExistsError):c.write_json(p,{'status':'FORGED_PASS'})
            self.assertEqual(p.read_bytes(),before)

if __name__=='__main__':unittest.main()
