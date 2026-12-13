"""Synthetic CPU math check of the EXISTING Hailo pose decoder; no HEF/device/model inference."""
import sys, types, unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_dataset import TASKS, KEYPOINTS
from wur_end_to_end_core import crop_transform, map_points
from ultralytics.nn.backends.hailo import HailoBackend
from ultralytics.nn.modules import DFL

class ExistingPoseDecoderTests(unittest.TestCase):
    def test_six_points_raw_decode_semantics_and_roi_translation(self):
        for task in ('peduncle_pose','petiole_pose'):
            backend=object.__new__(HailoBackend)  # never initialize HailoRT/VDevice
            backend.input_info=types.SimpleNamespace(shape=(32,32,3))
            backend.kpt_shape=[6,3];backend._anchors=None;backend._dfl=DFL()
            outputs=[]
            raw=np.array([[.25*(k+1),.125*(k+1),-.2*k] for k in range(6)],dtype=np.float32)
            for side in (4,2,1):
                outputs.extend([np.zeros((1,side,side,64),np.float32),
                                np.full((1,side,side,1),.8,np.float32),
                                np.broadcast_to(raw.reshape(18),(1,side,side,18)).copy()])
            result=backend._decode_pose(outputs)
            self.assertEqual(list(result.shape),[1,23,21])
            decoded=result[0,5:,0].reshape(6,3).numpy()
            expected=raw[:,:2]*16  # first anchor(0.5,0.5), stride8: (2*raw+anchor-.5)*stride
            np.testing.assert_allclose(decoded[:,:2],expected)
            np.testing.assert_allclose(decoded[:,2],1/(1+np.exp(-raw[:,2])),rtol=1e-6)
            self.assertAlmostEqual(float(result[0,4,0]),.8,places=6)  # class sigmoid is baked, not applied twice
            transform=crop_transform([100,50,132,82],(500,400),0)
            mapped=map_points(decoded[:,:2],transform)
            np.testing.assert_allclose(mapped,expected+[100,50])
            names=KEYPOINTS[TASKS[task]['source_category']]
            index=3 if task=='peduncle_pose' else 5
            self.assertEqual(names[index],'Pd_end')
            self.assertEqual(names[5 if task=='peduncle_pose' else 3],'Pd')

if __name__=='__main__':unittest.main()
