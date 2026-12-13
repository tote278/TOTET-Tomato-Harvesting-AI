import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_dataset import HARVEST,build_derivative,load_json,write_json,validate_derivative
from wur_runtime import keypoint_errors
from test_wur_integration import synthetic_source


class ValidatorBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='.wur-regression-',dir=HARVEST/'datasets/normalized')
        self.root=Path(self.temp.name);raw=self.root/'raw';synthetic_source(raw);self.dataset=self.root/'candidate'
        with contextlib.redirect_stdout(io.StringIO()):build_derivative(raw,self.dataset,preview_count=0,near_distance=0)
    def tearDown(self):self.temp.cleanup()

    def test_yaml_cannot_redirect_training_to_unreviewed_images(self):
        path=self.dataset/'detect/data.yaml';config=yaml.safe_load(path.read_text())
        config['path']='D:/unreviewed_dataset';config['train']='images/unreviewed'
        path.write_text(yaml.safe_dump(config))
        self.assertFalse(validate_derivative(self.dataset)['format_valid'])

    def test_annotation_metadata_and_label_rows_must_agree_with_source(self):
        path=self.dataset/'manifest.json';manifest=load_json(path)
        manifest['samples'][0]['annotations'][0]['class_id']=99
        write_json(path,manifest)
        self.assertFalse(validate_derivative(self.dataset)['format_valid'])

    def test_unmanifested_images_cannot_enter_yolo_directory(self):
        manifest=load_json(self.dataset/'manifest.json');sample=manifest['samples'][0]
        source=self.dataset/sample['image_relpath'];source.with_name('unreviewed.png').write_bytes(source.read_bytes())
        self.assertFalse(validate_derivative(self.dataset)['format_valid'])


class PoseMetricsRegressionTests(unittest.TestCase):
    def test_matched_visible_keypoints_produce_zero_pixel_error(self):
        class Tensor:
            def __init__(self,value):self.value=np.asarray(value)
            def __getitem__(self,key):return Tensor(self.value[key])
            def cpu(self):return self
            def numpy(self):return self.value
        result=SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor([[30,30,70,70]])),
            keypoints=SimpleNamespace(xy=Tensor([[[50,50]]*6]),conf=np.ones((1,6))))
        model=SimpleNamespace(predict=lambda *args,**kwargs:[result])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);row=[0,.5,.5,.4,.4]+[.5,.5,2]*6
            (root/'label.txt').write_text(' '.join(map(str,row)))
            sample={'sample_id':'peduncle_pose:ann1','source_annotation_ids':[1],'label_relpath':'label.txt',
                    'image_relpath':'fixture.png','width':100,'height':100}
            report=keypoint_errors(model,root,[sample],'peduncle_pose','cpu')
            self.assertEqual(report['per_keypoint']['Mtop']['mean_error_px'],0.)
            self.assertEqual(report['per_keypoint']['Mtop']['pck_005_bbox_diagonal_all_labelled'],1.)

if __name__=='__main__':unittest.main()
