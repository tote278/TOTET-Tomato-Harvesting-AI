"""Numerical contract regressions; synthetic tensors only, no hardware/model/epoch."""
import importlib,unittest
import numpy as np

def tensors():
    data=[]
    for side in (80,40,20):
        k=np.zeros((1,side,side,18),np.float32)
        for point in range(6):k[...,point*3]=point/8;k[...,point*3+1]=point/16
        data.extend([np.zeros((1,side,side,64),np.float32),np.zeros((1,side,side,1),np.float32),k])
    return data

class NativeDecoderTests(unittest.TestCase):
    def module(self):return importlib.import_module('harvest_ai.pi_staging.wur.decoder')

    def test_dfl16_anchor_and_visibility_formula_and_semantic_order(self):
        m=self.module();raw=tensors();raw[1][0,0,0,0]=.8
        for task in ('peduncle_pose','petiole_pose'):
            dense=m.decode_pose(raw,task)
            self.assertEqual(dense.shape,(1,23,8400))
            np.testing.assert_allclose(dense[0,:4,0],[4,4,120,120],rtol=0,atol=1e-5)
            self.assertAlmostEqual(float(dense[0,4,0]),.8,places=6)  # no double class sigmoid
            k=dense[0,5:,0].reshape(6,3)
            np.testing.assert_allclose(k[:,:2],np.array([[p*2,p] for p in range(6)]),atol=1e-6)
            np.testing.assert_allclose(k[:,2],.5,atol=1e-6)  # raw0 ->.5, never .622
            candidates=m.pose_candidates(dense,task,confidence=.25,iou=.7)
            self.assertEqual(len(candidates),1);self.assertEqual(candidates[0]['anchor_id'],0)
            names=m.KEYPOINTS[task]
            self.assertEqual(names[3],'Pd_end' if task=='peduncle_pose' else 'Pd')
            self.assertEqual(names[5],'Pd' if task=='peduncle_pose' else 'Pd_end')

    def test_wrong_order_padding_invalid_shape_dtype_and_nan_rejected(self):
        m=self.module()
        for bad in ('order','padding','shape','dtype','nan','count'):
            raw=tensors()
            if bad=='order':raw[1],raw[2]=raw[2],raw[1]
            if bad=='padding':raw[2]=np.zeros((1,80,80,24),np.float32)
            if bad=='shape':raw[0]=np.zeros((1,79,80,64),np.float32)
            if bad=='dtype':raw[0]=raw[0].astype(np.uint8)
            if bad=='nan':raw[0][0,0,0,0]=np.nan
            if bad=='count':raw.pop()
            with self.subTest(bad=bad),self.assertRaises(ValueError):m.decode_pose(raw,'peduncle_pose')

    def test_activation_contract_and_empty_detection(self):
        m=self.module();raw=tensors()
        with self.assertRaises(ValueError):m.decode_pose(raw,'peduncle_pose',visibility_activation='probabilities')
        raw[1][0,0,0,0]=1.1
        with self.assertRaises(ValueError):m.decode_pose(raw,'peduncle_pose')
        self.assertEqual(m.pose_candidates(m.decode_pose(tensors(),'petiole_pose'),'petiole_pose'),[])

    def test_inverse_letterbox_roi_frame_binding_and_no_double_projection(self):
        m=self.module();raw=tensors();raw[1][0,0,0,0]=.8
        candidates=m.pose_candidates(m.decode_pose(raw,'peduncle_pose'),'peduncle_pose')
        transform={'original_hw':[100,200],'input_hw':[640,640],'scale_xy':[3.2,3.2],'pad_xy':[0,160]}
        result=m.restore_candidates(candidates,transform,'peduncle_pose',roi_id='case-A')
        self.assertEqual(result[0]['instance_id'],'case-A:anchor-0')
        np.testing.assert_allclose(result[0]['keypoints'][0]['xy_roi_px'],[0,-50],atol=1e-6)
        with self.assertRaises(ValueError):m.restore_candidates(candidates,{**transform,'original_hw':[90,200]},'peduncle_pose',roi_id='case-A',expected_roi_size=[200,100])
        with self.assertRaises(ValueError):m.restore_candidates(candidates,transform,'peduncle_pose',roi_id='case-B',expected_roi_id='case-A')
        with self.assertRaises(ValueError):m.restore_candidates(candidates,{**transform,'scale_xy':[0,3.2]},'peduncle_pose')

if __name__=='__main__':unittest.main()
