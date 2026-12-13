"""Geometry audit invariants; fixtures only, never inference or annotations editing."""
import sys
import unittest
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_geometry_audit import check_region,point_diagnostics,classify_case
from wur_end_to_end_core import Config,infer_image
from test_wur_end_to_end import candidate
from PIL import Image


def fixture():
    result=infer_image(Image.new('RGB',(100,100)),lambda image:[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]}],
        lambda *args:[candidate([3,3,23,23])],Config())
    ann={'id':1,'class_id':2,'bbox':[10,10,20,20],'keypoints':sum(([22+i,22+i,2] for i in range(6)),[])}
    return result['regions'][0],ann


class GeometryAuditTests(unittest.TestCase):
    def test_crop_bound_distinguishes_unreachable_pck_from_small_truncation(self):
        from wur_geometry_evidence import crop_error_bound
        point={'gt_valid':True,'gt_xy_source_px':[35,20]}
        result=crop_error_bound(point,[7,7,33,33],[10,10,20,20],.05)
        self.assertEqual(result['outside_distance_px'],2.)
        self.assertTrue(result['PCK_unreachable_with_crop_bound'])
        point['gt_xy_source_px']=[33.1,20]
        self.assertFalse(crop_error_bound(point,[7,7,33,33],[10,10,20,20],.05)['PCK_unreachable_with_crop_bound'])

    def test_paired_comparison_never_pairs_different_annotation_ids(self):
        from wur_geometry_evidence import paired_points
        r,a=fixture();points=point_diagnostics(a,r,Config())
        case={'source_image_id':1,'source_annotation_id':1,'match':{'keypoint_errors':[{'name':'Pd_end'}]},'points':points}
        changed=deepcopy(case);changed['points'][3]['error_px']=10.
        wrong_id=deepcopy(case);wrong_id['source_annotation_id']=2;wrong_id['points'][3]['error_px']=1000.
        analyses={'baseline/gt_roi':{'cases':[case]},'chosen/predicted_roi':{'cases':[changed,wrong_id]},
                  'chosen/expanded_roi':{'cases':[changed,wrong_id]}}
        rows,summary=paired_points(analyses,'chosen')
        self.assertEqual(len(rows),2)
        self.assertTrue(all(x['source_annotation_id']==1 for x in rows))
        self.assertTrue(all(x['mean_difference_px']==10. for x in summary))

    def test_high_default_oks_can_fail_strict_pixel_pck(self):
        import torch,math
        from ultralytics.utils.metrics import kpt_iou
        gt=torch.tensor([[[50.,50.,2.]]*6]);prediction=torch.tensor([[[60.,50.,.99]]*6])
        oks=float(kpt_iou(gt,prediction,torch.tensor([5300.]),[1/6]*6)[0,0])
        self.assertGreater(oks,.9)
        self.assertGreater(10.,.05*math.hypot(100,100))

    def test_reviewer_card_uses_saved_points_and_leaves_source_unchanged(self):
        import tempfile
        from wur_geometry_visuals import render_review_pack
        from wur_dataset import HARVEST,KEYPOINTS,SKELETONS,sha256
        r,a=fixture();a.update(keypoint_names=KEYPOINTS['6kp_peduncle'],skeleton=SKELETONS['6kp_peduncle'])
        with tempfile.TemporaryDirectory(prefix='.geometry-test-',dir=HARVEST/'reports') as temp:
            root=Path(temp);source=root/'source.png';Image.new('RGB',(100,100)).save(source);before=sha256(source)
            output=root/'views';output.mkdir()
            case={'case_id':'synthetic-audit','source_image_id':1,'source_annotation_id':1,'class_name':'peduncle','group_id':'synthetic',
                'roi_mode':'expanded_roi','source_image':str(source),'gt_annotation':a,'region':r,'points':point_diagnostics(a,r,Config()),
                'category':'GEOMETRY_PASS','priority_reasons':['UNIT_FIXTURE_NOT_REVIEW_EVIDENCE'],'annotation_review_status':'UNKNOWN'}
            analyses={('baseline','gt_roi'):{'cases':[case]},('chosen','expanded_roi'):{'cases':[case]}}
            render_review_pack([case],analyses,output,root)
            self.assertTrue((output/'index.html').is_file())
            self.assertTrue((output/case['evidence_card']).is_file())
            self.assertEqual(sha256(source),before)
            self.assertEqual(case['annotation_review_status'],'UNKNOWN')

    def test_stored_translation_schema_and_mask_check_detects_independent_corruption(self):
        region,_=fixture();self.assertEqual(check_region(region,Config()),[])
        for kind in ('coordinate','schema','mask','matrix'):
            with self.subTest(kind=kind):
                r=deepcopy(region)
                if kind=='coordinate':r['candidates'][0]['keypoints'][0]['xy_source_px'][0]+=2
                if kind=='schema':r['keypoint_names'][3],r['keypoint_names'][5]=r['keypoint_names'][5],r['keypoint_names'][3]
                if kind=='mask':r['candidates'][0]['keypoints'][0]['usable']=False
                if kind=='matrix':r['transform']['roi_to_source'][0][2]+=1
                self.assertTrue(check_region(r,Config()))

    def test_labelled_point_outside_crop_is_observed_crop_failure(self):
        r,a=fixture();a['keypoints'][9:12]=[70,70,2]
        points=point_diagnostics(a,r,Config())
        self.assertTrue(points[3]['outside_crop'])
        self.assertEqual(classify_case(a,r,{},points)['category'],'BBOX_CROP_ERROR')

    def test_no_region_is_detect_miss_without_fabricated_pose(self):
        _,a=fixture();case=classify_case(a,None,None,point_diagnostics(a,None,Config()))
        self.assertEqual(case['category'],'DETECT_MISS')

    def test_geometry_pass_and_localization_error_are_relative_to_gt(self):
        r,a=fixture();p=point_diagnostics(a,r,Config())
        self.assertEqual(classify_case(a,r,{'STRUCTURAL_GEOMETRY_PASS':True},p)['category'],'GEOMETRY_PASS')
        r['candidates'][0]['keypoints'][3]['xy_source_px']=[12,12]
        p=point_diagnostics(a,r,Config())
        self.assertEqual(classify_case(a,r,{},p)['category'],'KEYPOINT_LOCALIZATION_ERROR')

    def test_low_confidence_or_zero_gt_is_unknown_not_annotation_fault(self):
        r,a=fixture()
        for k in range(6):r['candidates'][0]['keypoints'][k]['usable']=False
        a['keypoints'][-3:]=[0,0,0]
        p=point_diagnostics(a,r,Config())
        self.assertIsNone(p[5]['error_px']);self.assertFalse(p[5]['outside_crop'])
        self.assertEqual(classify_case(a,r,{},p)['category'],'UNKNOWN')

    def test_identity_suspicion_is_not_confirmed_physical_misassociation(self):
        r,a=fixture();p=point_diagnostics(a,r,Config())
        c=classify_case(a,r,{'association_ambiguous':True},p)
        self.assertEqual(c['category'],'INSTANCE_ASSOCIATION_SUSPECT')
        self.assertFalse(c['physical_cause_confirmed'])

if __name__=='__main__':unittest.main()
