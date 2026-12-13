"""Metric semantics and calibration guard tests; no model/inference/training."""
import sys
import unittest
from pathlib import Path
from copy import deepcopy
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_end_to_end_core import Config,infer_image
from wur_end_to_end_metrics import evaluate_records


def fixture(last_visibility=0):
    detect=lambda image:[{'class_id':3,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]}]
    candidate={'bbox_xyxy_px':[3,3,23,23],'confidence':.9,
        'keypoints':[{'xy_roi_px':[15+i,15+i],'confidence':.9 if i<5 else .0001} for i in range(6)]}
    result=infer_image(Image.new('RGB',(100,100)),detect,lambda *a:[candidate],Config())
    points=sum(([22+i,22+i,2 if i<5 else last_visibility] for i in range(6)),[])
    if not last_visibility:points[-3:]=[0,0,0]
    ann={'id':21957,'class_id':3,'bbox':[10,10,20,20],'keypoints':points}
    return [{'prediction':result,'ground_truth':[ann],'source_image_id':1,'group_id':'proxy'}]


class DiagnosisTests(unittest.TestCase):
    def test_validation_selection_excludes_test_and_oracle_controls(self):
        from wur_validation_calibrate import select_recommendation,validation_items,candidates
        from wur_dataset import WurError
        row={'candidate_id':'v','split':'val','scope':'FULL_104_VALIDATION','roi_mode':'expanded_roi',
             'metrics':{'structural_geometry_pass_rate_all_gt':.1,'pck_all_labelled':.4,'precision':.9,'recall':.4}}
        oracle=deepcopy(row);oracle['roi_mode']='gt_roi';oracle['metrics']['structural_geometry_pass_rate_all_gt']=1.
        test=deepcopy(row);test['split']='test';test['metrics']['structural_geometry_pass_rate_all_gt']=1.
        self.assertEqual(select_recommendation([test,oracle,row])['candidate_id'],'v')
        with self.assertRaises(WurError):select_recommendation([test,oracle])
        with self.assertRaises(WurError):validation_items({'samples':[]},'test')
        with self.assertRaises(WurError):validation_items({'samples':[]},'val')
        with self.assertRaises(WurError):candidates(Config(),{'schema':'wur_validation_grid_v1','split':'val',
            'candidates':[{'id':'baseline','overrides':{}},{'id':'bad','overrides':{'match_iou':.1}}]})

    def test_validation_cache_reuses_pixels_and_refuses_foreign_namespace(self):
        import tempfile
        from wur_validation_calibrate import CachedValidationModels
        from wur_dataset import WurError,write_json
        class Engine:
            def __init__(self):self.calls=0
            def detect(self,image):self.calls+=1;return []
            def pose(self,*args):raise AssertionError('unused')
        with tempfile.TemporaryDirectory() as temp:
            engine=Engine();cache=CachedValidationModels(engine,Path(temp),{'fixture':'same weights'},Config())
            image=Image.new('RGB',(10,10));cache.detect(image);cache.detect(image)
            self.assertEqual(engine.calls,1)
            other=Engine();again=CachedValidationModels(other,Path(temp),{'fixture':'same weights'},Config())
            again.detect(image);self.assertEqual(other.calls,0)
            write_json(Path(temp)/'namespace.json',{'split':'test'})
            with self.assertRaises(WurError):CachedValidationModels(other,Path(temp),{'fixture':'same weights'},Config())

    def test_gt_roi_control_is_explicit_and_preserves_petiole_order(self):
        from wur_validation_calibrate import gt_roi_control
        from test_wur_end_to_end import candidate
        sample={'sample_id':'petiole_pose:ann21957','task':'petiole_pose','crop_xyxy_px':[7,7,33,33]}
        gt={'id':21957,'class_id':3,'bbox':[10,10,20,20],'keypoints':[20,20,2]*5+[0,0,0]}
        p,truth=gt_roi_control(Image.new('RGB',(100,100)),[sample],[gt],lambda *a:[candidate([3,3,23,23])],Config())
        self.assertEqual(p['pose_input'],'GT_ROI_ORACLE_CONTROL_ONLY')
        self.assertEqual(p['regions'][0]['candidates'][0]['keypoints'][3]['name'],'Pd')
        self.assertFalse(p['READY_FOR_CUT']);self.assertEqual(truth,[gt])

    def test_source_audit_preserves_rare_valid_sixth_label_and_checks_projection(self):
        import tempfile,contextlib,io
        from test_wur_integration import synthetic_source
        from wur_dataset import HARVEST,load_json,write_json,sha256,build_derivative
        from wur_e2e_diagnose import visibility_audit
        with tempfile.TemporaryDirectory(prefix='.visibility-test-',dir=HARVEST/'datasets/normalized') as temp:
            root=Path(temp);raw=root/'raw';synthetic_source(raw)
            coco=load_json(raw/'snapshot/annotations.json');pet=[a for a in coco['annotations'] if len(a.get('keypoints',[]))==18 and a['category_id']==13]
            for ann in pet[1:]:ann['keypoints'][-3:]=[0,0,0]
            write_json(raw/'snapshot/annotations.json',coco)
            manifest=load_json(raw/'source_manifest.json')
            for entry in manifest['files']:
                path=raw/'snapshot'/entry['path'];entry.update(bytes=path.stat().st_size,sha256=sha256(path))
            write_json(raw/'source_manifest.json',manifest)
            candidate_root=root/'candidate'
            with contextlib.redirect_stdout(io.StringIO()):build_derivative(raw,candidate_root,preview_count=0,near_distance=0)
            audit=visibility_audit(candidate_root)
            self.assertEqual(audit['status'],'PASS')
            self.assertEqual(len(audit['petiole_Pd_end_valid_source_exceptions']),1)
            row=audit['petiole_Pd_end_valid_source_exceptions'][0]
            self.assertTrue(row['included_in_pose_derivative'])
            self.assertEqual(row['included_in_pose_derivative'][0]['last_keypoint_triplet'][2],2.)

    def test_validation_dry_run_does_not_construct_engine(self):
        import contextlib,io
        from unittest.mock import patch
        import wur_validation_calibrate as cal
        manifest={'samples':[{'task':'detect','split':'val','source_image_id':i} for i in range(104)]}
        with patch.object(cal,'read_config',return_value=({},Config())),\
             patch.object(cal,'load_json',side_effect=lambda path:manifest if Path(path).name=='manifest.json' else
                 {'schema':'wur_validation_grid_v1','split':'val','selection_rule':'fixture','candidates':[{'id':'baseline','overrides':{}}]}),\
             patch.object(cal,'validate_derivative',return_value={'format_valid':True}),\
             patch.object(cal,'model_evidence',return_value={}),patch.object(cal,'sha256',return_value='fixture'),\
             patch.object(cal,'OfflineModels',side_effect=AssertionError('GPU/model forbidden')),\
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cal.main(['--dry-run']),0)

    def test_full104_calibration_orchestration_with_fake_predictions_only(self):
        import tempfile,contextlib,io
        from wur_validation_calibrate import calibrate,select_recommendation
        from wur_dataset import sha256
        class Fake:
            def detect(self,image):return [{'class_id':3,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]}]
            def pose(self,task,image):
                w,h=image.size
                return [{'bbox_xyxy_px':[0,0,w,h],'confidence':.9,'keypoints':[
                    {'xy_roi_px':[w/2,h/2],'confidence':.9 if k<5 else .0001} for k in range(6)]}]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);items=[];samples=[]
            for i in range(104):
                path=root/f'image_{i}.png';Image.new('RGB',(100,100),(i,100,10)).save(path)
                ann={'id':i+1,'class_id':3,'bbox':[10,10,20,20],'keypoints':[20,20,2]*5+[0,0,0]}
                s={'task':'detect','source_image_id':i,'split':'val','image_relpath':path.name,'image_sha256':sha256(path),
                   'source_annotations':[ann],'group_id':'synthetic_fixture'}
                items.append(s);samples.append(s);samples.append({'task':'petiole_pose','split':'val',
                    'source_image_id':i,'sample_id':f'petiole_pose:ann{i+1}','crop_xyxy_px':[7,7,33,33]})
            with contextlib.redirect_stdout(io.StringIO()):
                rows=calibrate(items,{'samples':samples},root,[('baseline',Config())],Fake(),root/'fixture-results')
            self.assertEqual(len(rows),3)
            for row in rows:
                self.assertEqual(row['metrics']['structural_pose_evaluable_gt'],104)
                self.assertEqual(row['metrics']['pose_success_gt'],0)
            self.assertEqual(select_recommendation(rows)['roi_mode'],'expanded_roi')
            from wur_dataset import load_json
            oracle=load_json(root/'fixture-results/baseline/gt_roi/metrics.json')
            self.assertEqual(oracle['pose_input'],'GT_ROI_ORACLE_CONTROL_ONLY')
            self.assertTrue(oracle['detection_metrics_are_oracle'])

    def test_five_labelled_petiole_points_are_evaluable_without_imputing_sixth(self):
        records=fixture();before=deepcopy(records);m=evaluate_records(records,Config())
        self.assertEqual(m['aggregate']['pose_success_gt'],0)  # legacy definition retained
        self.assertEqual(m['aggregate']['structural_pose_evaluable_gt'],1)
        self.assertEqual(m['aggregate']['keypoints_labelled'],5)
        self.assertEqual(m['aggregate']['keypoints_measured'],5)
        self.assertEqual(m['per_keypoint']['petiole/Pd_end']['status'],'NOT_EVALUABLE_NO_GT')
        self.assertIsNone(m['per_keypoint']['petiole/Pd_end']['pck_all_labelled'])
        self.assertEqual(m['matches'][0]['gt_valid_keypoint_indices'],[0,1,2,3,4])
        self.assertFalse(m['matches'][0]['READY_FOR_CUT'])
        self.assertEqual(records,before)  # immutable stored predictions/labels

    def test_rare_valid_petiole_sixth_point_is_required(self):
        m=evaluate_records(fixture(last_visibility=2),Config())
        self.assertEqual(m['aggregate']['structural_pose_evaluable_gt'],0)
        self.assertEqual(m['aggregate']['keypoints_labelled'],6)
        self.assertEqual(m['matches'][0]['gt_valid_keypoint_indices'],list(range(6)))

    def test_valid_but_unconfident_other_point_is_not_excused(self):
        records=fixture();records[0]['prediction']['regions'][0]['candidates'][0]['keypoints'][2]['usable']=False
        m=evaluate_records(records,Config());self.assertEqual(m['aggregate']['structural_pose_evaluable_gt'],0)

    def test_all_visibility_zero_and_wrong_geometry_are_not_evaluable(self):
        for kind in ('no_gt','wrong_box'):
            records=fixture()
            if kind=='no_gt':records[0]['ground_truth'][0]['keypoints']=[0,0,0]*6
            else:records[0]['prediction']['regions'][0]['candidates'][0]['bbox_xyxy_source_px']=[70,70,90,90]
            m=evaluate_records(records,Config())
            self.assertEqual(m['aggregate']['structural_pose_evaluable_gt'],0)

    def test_no_gt_points_does_not_change_legacy_confidence_counter(self):
        records=fixture();records[0]['ground_truth'][0]['keypoints']=[0,0,0]*6
        roi=records[0]['prediction']['regions'][0];roi['status']='SUCCESS'
        roi['candidates'][0]['keypoints'][5]['usable']=True
        result=evaluate_records(records,Config())
        self.assertEqual(result['aggregate']['pose_success_gt'],1)
        self.assertEqual(result['aggregate']['structural_pose_evaluable_gt'],0)

    def test_pd_end_zero_labelled_row_always_present_even_with_no_detections(self):
        records=fixture();records[0]['prediction']['regions']=[]
        m=evaluate_records(records,Config())
        self.assertEqual(m['aggregate']['fn'],1)
        self.assertEqual(m['per_keypoint']['petiole/Pd_end']['labelled'],0)

if __name__=='__main__':unittest.main()
