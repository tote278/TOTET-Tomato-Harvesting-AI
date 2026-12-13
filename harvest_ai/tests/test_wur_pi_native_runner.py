"""Static-input/cached hardware bindings; these tests never allocate Hailo."""
import hashlib
import unittest
from harvest_ai.pi_staging.wur.runner import validate_plan, cached_detections, ensure_free,validate_cached_pixels,decode_detect_result

class NativeRunnerTests(unittest.TestCase):
    def test_plan_rejects_test_gt_or_unbound_cache(self):
        plan={'split':'val','pose_input':'PREDICTED_DETECT_BOX_PLUS_CONTEXT_ONLY',
              'cases':[{'source_image_id':123,'sample_id':'detect:image123','image_file':'image.jpg','image_sha256':'a'*64}],
              'cached_detect_sha256':'b'*64}
        validate_plan(plan)
        for key,value in [('split','test'),('pose_input','GT_ROI'),('cached_detect_sha256',None)]:
            with self.subTest(key=key),self.assertRaises(ValueError):validate_plan(dict(plan,**{key:value}))
        with self.assertRaises(ValueError):validate_plan(dict(plan,cases=plan['cases']*2))

    def test_cache_binds_model_sample_pixels_size_and_schema(self):
        model={'hef_sha256':'a'*64,'samples':[{'sample_id':'detect:image123','source_image_id':123,
               'letterbox':{'original_hw':[80,100]},'detections':[{'class_id':2,'confidence':.7,'xyxy':[10,10,50,50]}]}]}
        case={'sample_id':'detect:image123','source_image_id':123}
        self.assertEqual(cached_detections(model,case,(100,80),'a'*64)[0]['class_id'],2)
        for bad,shape,sha in [(dict(case,source_image_id=124),(100,80),'a'*64),(case,(80,100),'a'*64),(case,(100,80),'c'*64)]:
            with self.assertRaises(ValueError):cached_detections(model,bad,shape,sha)

    def test_busy_or_inconclusive_never_allocates(self):
        from subprocess import CompletedProcess
        ensure_free(lambda *a,**k:CompletedProcess(a,1,'',''))
        for code,out,err in [(0,'1234',''),(1,'','permission denied'),(2,'','oops')]:
            with self.subTest(code=code),self.assertRaises(RuntimeError):
                ensure_free(lambda *a,**k:CompletedProcess(a,code,out,err))

    def test_same_size_different_pixels_cannot_reuse_detect(self):
        import numpy as np
        before=np.zeros((640,640,3),dtype=np.uint8);after=before.copy();after[100,100,0]=1
        box={'original_hw':[80,100],'input_hw':[640,640],'scale_xy':[6.4,6.4],'pad_xy':[0,64]}
        validate_cached_pixels(before,before.copy(),box,box)
        with self.assertRaises(ValueError):validate_cached_pixels(after,before,box,box)
        with self.assertRaises(ValueError):validate_cached_pixels(before,before,box,dict(box,pad_xy=[0,63]))

    def test_live_detect_reuses_parser_without_silent_output_selection(self):
        from types import SimpleNamespace
        calls=[]
        def parser(value,transform,count,threshold):
            calls.append((value,transform,count,threshold))
            return [SimpleNamespace(class_id=2,confidence=.8,xyxy=(10,20,30,40))]
        result=decode_detect_result({'nms':'real-output'},[{'name':'nms','classes':4}],{'source':'frame'},parser)
        self.assertEqual(result,[{'class_id':2,'confidence':.8,'bbox_xyxy_px':[10,20,30,40]}])
        self.assertEqual(calls,[('real-output',{'source':'frame'},4,.5)])
        for outputs,contract in [({'wrong':'x'},[{'name':'nms','classes':4}]),({'nms':'x','extra':'x'},[{'name':'nms','classes':4}]),({'nms':'x'},[{'name':'nms','classes':1}])]:
            with self.assertRaises(ValueError):decode_detect_result(outputs,contract,{},parser)

if __name__=='__main__':unittest.main()
