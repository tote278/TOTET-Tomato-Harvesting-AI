"""Predicted-ROI orchestration/identity regressions with fake callbacks, no model/device."""
import hashlib,importlib,unittest
import numpy as np
from PIL import Image

class NativePipelineTests(unittest.TestCase):
    def api(self):return importlib.import_module('harvest_ai.pi_staging.wur.pipeline')
    def image(self):return Image.fromarray(np.arange(80*100*3,dtype=np.uint8).reshape(80,100,3))
    def provider(self,task,crop,job_id):
        candidate={'anchor_id':7,'instance_id':job_id+':anchor-7','class_id':0,'confidence':.9,
            'coordinate_frame':'native_ROI_pixels','bbox_xyxy_px':[6,6,46,46],
            'keypoints':[{'xy_roi_px':[20+i,20],'confidence':.9} for i in range(6)]}
        return {'task':task,'candidates':[candidate],'crop_rgb_sha256':hashlib.sha256(np.asarray(crop).tobytes()).hexdigest(),
                'roi_size':list(crop.size),'job_id':job_id}

    def test_empty_detection_and_nonstructural_do_not_call_pose(self):
        m=self.api()
        def fail(*args):raise AssertionError('Pose must not run')
        for detections in ([],[{'class_id':0,'confidence':.9,'bbox_xyxy_px':[1,1,40,40]}]):
            out=m.process_image(self.image(),detections,fail,image_id=201)
            self.assertEqual(out['prediction']['reason'],'NO_STRUCTURAL_ROI')
            self.assertEqual(out['jobs'],[]);self.assertFalse(out['prediction']['READY_FOR_CUT'])

    def test_crop_is_predicted_only_and_source_projection_reuses_original_core(self):
        m=self.api();seen=[]
        def provider(task,crop,job_id):seen.append(crop.copy());return self.provider(task,crop,job_id)
        out=m.process_image(self.image(),[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[20,10,60,50]}],provider,image_id=201)
        region=out['prediction']['regions'][0]
        self.assertEqual(region['transform']['crop_xyxy_px'],[14,4,66,56])
        np.testing.assert_array_equal(np.asarray(seen[0]),np.asarray(self.image())[4:56,14:66])
        self.assertEqual(region['candidates'][0]['keypoints'][0]['xy_source_px'],[34.,24.])
        self.assertEqual(region['candidates'][0]['anchor_id'],7)
        self.assertIn('image201',region['candidates'][0]['instance_id'])
        self.assertEqual(region['status'],'SUCCESS');self.assertFalse(region['READY_FOR_CUT'])

    def test_wrong_crop_or_coordinate_frame_is_rejected(self):
        m=self.api();detections=[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[20,10,60,50]}]
        for bad in ('hash','size','identity','frame'):
            def provider(task,crop,job_id):
                row=self.provider(task,crop,job_id)
                if bad=='hash':row['crop_rgb_sha256']='0'*64
                if bad=='size':row['roi_size']=[1,2]
                if bad=='identity':row['job_id']='previous-case'
                if bad=='frame':row['candidates'][0]['coordinate_frame']='source_pixels'
                return row
            with self.subTest(bad=bad),self.assertRaises(ValueError):m.process_image(self.image(),detections,provider,image_id=201)

    def test_multiple_matching_instances_remain_ambiguous(self):
        m=self.api()
        def provider(task,crop,job_id):
            import copy
            out=self.provider(task,crop,job_id);second=copy.deepcopy(out['candidates'][0]);second['anchor_id']=8
            out['candidates'].append(second);return out
        out=m.process_image(self.image(),[{'class_id':3,'confidence':.9,'bbox_xyxy_px':[20,10,60,50]}],provider,image_id=201)
        region=out['prediction']['regions'][0]
        self.assertEqual(region['status'],'AMBIGUOUS');self.assertIsNone(region['selected_index'])

if __name__=='__main__':unittest.main()
