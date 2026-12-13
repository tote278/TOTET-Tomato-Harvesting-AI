"""Synthetic inference and metrics tests; no training or real model construction."""
import sys
import unittest
from pathlib import Path
from copy import deepcopy
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_end_to_end_core import crop_transform,choose_pose,infer_image,map_points,Config
from wur_end_to_end_metrics import evaluate_records,assignment


def candidate(box,confidence=.9,point_conf=.9):
    return {'bbox_xyxy_px':box,'confidence':confidence,'keypoints':[{'xy_roi_px':[15.+i,15.+i],
                'confidence':point_conf} for i in range(6)]}


class EndToEndTests(unittest.TestCase):
    def test_hungarian_cost_matches_brute_force_on_rectangular_cases(self):
        import itertools
        import numpy as np
        random=np.random.default_rng(42)
        for n in (1,2,3):
            for _ in range(8):
                cost=random.normal(size=(n,n+2));chosen=assignment(cost)
                actual=sum(cost[i,j] for i,j in chosen)
                expected=min(sum(cost[i,j] for i,j in enumerate(cols)) for cols in itertools.permutations(range(n+2),n))
                self.assertAlmostEqual(actual,expected)

    def test_crop_clipping_and_coordinate_roundtrip(self):
        t=crop_transform([-5,10,25,50],(100,80),.2)
        self.assertEqual(t['crop_xyxy_px'],[0,2,30,58])
        self.assertEqual(map_points([[1,2]],t),[[1.,4.]])
        self.assertEqual(t['roi_to_source'],[[1,0,0],[0,1,2],[0,0,1]])
        with self.assertRaises(ValueError):crop_transform([0,0,float('nan'),1],(20,20),.1)

    def test_main_pose_is_selected_by_detect_anchor_not_confidence(self):
        cfg=Config();t=crop_transform([10,10,30,30],(80,80),.5)
        wrong=candidate([30,30,40,40],.99);right=candidate([10,10,30,30],.7)
        decision=choose_pose([wrong,right],[10,10,30,30],t,cfg)
        self.assertEqual(decision['selected_index'],1)
        self.assertEqual(decision['status'],'SUCCESS')

    def test_multiple_matching_pose_instances_are_ambiguous(self):
        cfg=Config();t=crop_transform([10,10,30,30],(80,80),.5)
        d=choose_pose([candidate([10,10,30,30]),candidate([11,10,31,30])],[10,10,30,30],t,cfg)
        self.assertEqual(d['status'],'AMBIGUOUS');self.assertIsNone(d['selected_index'])

    def test_low_confidence_and_partial_keypoints_are_unknown(self):
        t=crop_transform([10,10,30,30],(80,80),.5)
        d=choose_pose([candidate([10,10,30,30],point_conf=.2)],[10,10,30,30],t,Config())
        self.assertEqual(d['status'],'UNKNOWN');self.assertEqual(d['reason'],'INSUFFICIENT_KEYPOINT_CONFIDENCE')
        self.assertEqual(choose_pose([], [10,10,30,30],t,Config())['reason'],'NO_POSE_INSTANCE')

    def test_inference_routes_predicted_crops_and_preserves_distinct_schemas(self):
        calls=[]
        def detect(image):return [{'class_id':2,'confidence':.8,'bbox_xyxy_px':[10,10,30,30]},
                                  {'class_id':3,'confidence':.8,'bbox_xyxy_px':[50,50,70,70]}]
        def pose(task,image):
            calls.append((task,image.size));return [candidate([3,3,23,23])]
        result=infer_image(Image.new('RGB',(100,100)),detect,pose,Config())
        self.assertEqual([x[0] for x in calls],['peduncle_pose','petiole_pose'])
        self.assertEqual([x[1] for x in calls],[(26,26),(26,26)])
        self.assertEqual(result['regions'][0]['keypoint_names'][3],'Pd_end')
        self.assertEqual(result['regions'][1]['keypoint_names'][3],'Pd')
        point=result['regions'][0]['candidates'][0]['keypoints'][0]
        self.assertEqual(point['xy_source_px'],[22.,22.])

    def test_no_detections_and_tiny_crop_never_call_pose(self):
        def forbidden(*args):raise AssertionError('Pose must not run')
        result=infer_image(Image.new('RGB',(100,100)),lambda image:[],forbidden,Config())
        self.assertEqual(result['status'],'UNKNOWN');self.assertEqual(result['reason'],'NO_STRUCTURAL_ROI')
        r=infer_image(Image.new('RGB',(100,100)),lambda image:[{'class_id':2,'confidence':.8,'bbox_xyxy_px':[1,1,2,2]}],forbidden,Config())
        self.assertFalse(r['regions'][0]['pose_attempted'])

    def test_metrics_count_missed_detects_in_end_to_end_denominators(self):
        ann={'id':1,'class_id':2,'bbox':[10,10,20,20],'keypoints':[15,15,2]*6}
        result=infer_image(Image.new('RGB',(100,100)),lambda image:[],lambda *args:[],Config())
        metric=evaluate_records([{'prediction':result,'ground_truth':[ann],'source_image_id':1,'group_id':'proxy'}],Config())
        self.assertEqual(metric['aggregate']['fn'],1)
        self.assertEqual(metric['aggregate']['pose_success_gt'],0)
        self.assertEqual(metric['aggregate']['keypoints_labelled'],6)
        self.assertEqual(metric['aggregate']['pck_all_labelled'],0.)
        self.assertIsNone(metric['aggregate']['mean_keypoint_error_px_conditional'])

    def test_one_to_one_matching_and_transform_error_on_source_pixels(self):
        image=Image.new('RGB',(100,100))
        detect=lambda im:[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]},
                          {'class_id':2,'confidence':.8,'bbox_xyxy_px':[10,10,30,30]}]
        result=infer_image(image,detect,lambda *args:[candidate([3,3,23,23])],Config())
        ann={'id':1,'class_id':2,'bbox':[10,10,20,20],'keypoints':sum(([22+i,22+i,2] for i in range(6)),[])}
        m=evaluate_records([{'prediction':result,'ground_truth':[ann],'source_image_id':1,'group_id':'g'}],Config())
        self.assertEqual((m['aggregate']['tp'],m['aggregate']['fp'],m['aggregate']['fn']),(1,1,0))
        self.assertEqual(m['aggregate']['keypoints_measured'],6)
        self.assertEqual(m['aggregate']['mean_keypoint_error_px_conditional'],0.)
        self.assertEqual(m['per_proxy_group']['g']['mean_keypoint_error_px_conditional'],0.)

    def test_ambiguous_gt_association_excluded_from_coordinate_error(self):
        detect=lambda im:[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]}]
        r=infer_image(Image.new('RGB',(100,100)),detect,lambda *a:[candidate([3,3,23,23])],Config())
        a={'id':1,'class_id':2,'bbox':[10,10,20,20],'keypoints':[22,22,2]*6}
        b=deepcopy(a);b['id']=2
        m=evaluate_records([{'prediction':r,'ground_truth':[a,b],'source_image_id':1,'group_id':'g'}],Config())
        self.assertEqual(m['aggregate']['ambiguous_gt_matches'],1)
        self.assertEqual(m['aggregate']['keypoints_measured'],0)

    def test_partial_pose_remains_unknown_but_confident_matched_points_are_measured(self):
        c=candidate([3,3,23,23]);c['keypoints'][5]['confidence']=.1
        detect=lambda im:[{'class_id':2,'confidence':.9,'bbox_xyxy_px':[10,10,30,30]}]
        result=infer_image(Image.new('RGB',(100,100)),detect,lambda *a:[c],Config())
        gt={'id':1,'class_id':2,'bbox':[10,10,20,20],'keypoints':sum(([22+i,22+i,2] for i in range(6)),[])}
        metric=evaluate_records([{'prediction':result,'ground_truth':[gt],'source_image_id':1,'group_id':'g'}],Config())
        self.assertEqual(result['regions'][0]['status'],'UNKNOWN')
        self.assertEqual(metric['aggregate']['pose_success_gt'],0)
        self.assertEqual(metric['aggregate']['keypoints_measured'],5)
        self.assertEqual(metric['aggregate']['pck_all_labelled'],5/6)

    def test_export_handles_unknown_and_six_point_predictions_without_gt(self):
        import tempfile
        import csv
        from wur_end_to_end_visuals import save_image_artifacts,export_tables,write_report
        image=Image.new('RGB',(100,100))
        for detections in ([],[{'class_id':3,'confidence':.8,'bbox_xyxy_px':[10,10,30,30]}]):
            with self.subTest(detections=detections),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);p=infer_image(image,lambda im:detections,lambda *a:[candidate([3,3,23,23])],Config())
                save_image_artifacts(image,p,root,'fixture',Config())
                r={'prediction':p,'source_image':'synthetic.png','source_sha256':'fixture','source_image_id':1}
                export_tables(root,[r],'fake-model-hash')
                write_report(root,[r],{'evaluation_scope':'UNIT_FIXTURE','threshold_origin':'FIXTURE'})
                self.assertTrue((root/'contact-sheet-001.jpg').is_file())
                self.assertTrue((root/p['overlay_path']).is_file())
                with (root/'keypoints.csv').open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
                self.assertEqual(len(rows),6 if detections else 1)
                if detections:self.assertEqual(rows[3]['keypoint_name'],'Pd')
                else:self.assertEqual(rows[0]['reason'],'NO_STRUCTURAL_ROI')

    def test_cli_dry_run_never_loads_models_or_creates_output(self):
        import contextlib,io,tempfile
        from unittest.mock import patch
        import wur_end_to_end as cli
        manifest={'samples':[{'task':'detect','split':'test','source_image_id':i,'image_relpath':f'fake/{i}.jpg'} for i in range(101)],'source_coco_sha256':'fixture'}
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'must-not-exist'
            with patch.object(cli,'validate_derivative',return_value={'format_valid':True}),\
                 patch.object(cli,'load_json',return_value=manifest),\
                 patch.object(cli,'read_config',return_value=({'threshold_origin':'FIXTURE'},Config())),\
                 patch.object(cli,'model_evidence',return_value={}),patch.object(cli,'sha256',return_value='fixture'),\
                 patch.object(cli,'OfflineModels',side_effect=AssertionError('no model allowed')),\
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['--mode','evaluate','--dry-run','--output',str(output)]),0)
            self.assertFalse(output.exists())

    def test_output_cannot_overwrite_or_enter_protected_datasets(self):
        import tempfile
        from wur_dataset import HARVEST,WurError
        from wur_end_to_end import new_output
        with self.assertRaises(WurError):new_output(HARVEST/'datasets/forbidden-e2e')
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):new_output(Path(temp))

    def test_rgb_input_respects_exif_display_coordinates(self):
        import tempfile
        from wur_end_to_end import read_rgb
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'oriented.jpg';image=Image.new('RGB',(40,20));exif=Image.Exif();exif[274]=6
            image.save(path,exif=exif)
            rgb=read_rgb(path)
            self.assertEqual(rgb.mode,'RGB');self.assertEqual(rgb.size,(20,40))

if __name__=='__main__':unittest.main()
