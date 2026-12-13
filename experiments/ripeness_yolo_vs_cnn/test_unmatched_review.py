import copy
import json
import sys
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_unmatched_review import bounds,verified_rgb,sha,select_cases


def fixture():
    d={'detection_id':2,'xyxy':[0.,0.,9.,9.],'class_id':0,'score':.3}
    image={'source_key':'train:7','source_sha256':'s','detections':[d]}
    cnn=[dict(image,detections=[dict(d,cnn_class_id=0,cnn_probabilities=[.8,.1,.1])])]
    row={'source_key':'train:7','source_sha256':'s','detection_id':'2','xyxy':json.dumps(d['xyxy']),
         'class_id':'0','score':'.3','cnn_class_id':'0','cnn_ripe_probability':'.8','gt':'','gt_object_id':'','iou':'',
         'B':'NEEDS_REOBSERVATION','C':'fully_ripe'}
    return [row],{'images':[image]},[],cnn,{'rules':{'B':{'threshold':.4},'C':{'threshold':.5}}}


def test_select_by_identity_no_rematching():
    args=fixture(); assert select_cases(*args)==args[0]


@pytest.mark.parametrize('field,value',[('xyxy','[1,0,9,9]'),('source_sha256','bad'),('detection_id','3'),('gt','0'),('B','fully_ripe')])
def test_mismatch_rejected(field,value):
    args=fixture(); args[0][0][field]=value
    with pytest.raises(ValueError): select_cases(*args)


def test_duplicate_ids_rejected():
    args=fixture(); args[0].append(copy.deepcopy(args[0][0]))
    with pytest.raises(ValueError): select_cases(*args)


def test_crop_floor_ceil_and_invalid():
    assert bounds([.2,.7,9.2,9.8],(10,10))==[0,0,10,10]
    for box in [[-1,0,9,9],[0,0,11,9],[1,1,1,2],[0,0,float('nan'),9]]:
        with pytest.raises(ValueError): bounds(box,(10,10))


def test_missing_and_sha_blockers(tmp_path):
    p=tmp_path/'source.png'; target=tmp_path/'prepared.png'
    with pytest.raises(FileNotFoundError): verified_rgb(p,target,'x')
    Image.new('RGB',(10,20)).save(p); Image.new('RGB',(10,20)).save(target)
    with pytest.raises(ValueError,match='SHA'): verified_rgb(p,target,'bad')
    assert verified_rgb(p,target,sha(p)).size==(10,20)
    Image.new('RGB',(20,10)).save(target)
    with pytest.raises(ValueError,match='dimensions'): verified_rgb(p,target,sha(p))


def test_exif_is_applied_before_dimension_check(tmp_path):
    p=tmp_path/'source.jpg'; target=tmp_path/'prepared.png'
    im=Image.new('RGB',(10,20)); exif=im.getexif(); exif[274]=6; im.save(p,exif=exif)
    Image.new('RGB',(20,10)).save(target)
    assert verified_rgb(p,target,sha(p)).size==(20,10)


def test_real_29_assets_blank_and_no_test_reads(monkeypatch):
    from verify_unmatched_review import verify_assets
    original=Path.open
    def guarded(path,*args,**kwargs):
        name=path.resolve().as_posix()
        assert not any(s in name for s in ['/evaluation_test/','/yolo_test.json','/laboro_little/test/','/annotations/','/data_v3/manifest.json','/v41/'])
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    assert verify_assets()['pixel_verified_cases']==29
