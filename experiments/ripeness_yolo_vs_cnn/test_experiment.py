import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (CLASSES, SOURCE_CLASSES, assert_same_boxes, check_leakage, crop,
                  crop_bounds, mapping, match_boxes, metrics, phash, read, rgb)


def test_mapping_by_name_not_category_order_or_id():
    assert mapping([{'id':9,'name':'l_green'},{'id':3,'name':'l_fully_ripened'},{'id':11,'name':'l_half_ripened'}]) == {9:2,3:0,11:1}


@pytest.mark.parametrize('names',[['leaf','l_half_ripened','l_green'],['l_green']*3,['l_green','l_fully_ripened']])
def test_bad_classes_rejected(names):
    with pytest.raises(ValueError): mapping([{'id':i,'name':n} for i,n in enumerate(names)])


def test_clipped_fractional_crop_and_aspect():
    im=Image.new('RGB',(20,10),'red')
    assert crop_bounds([-1.4,-2.1,19.4,12.7],20,10)==(0,0,20,10)
    result=crop(im,[-1.4,-2.1,19.4,12.7],96)
    assert result.shape==(96,96,3)
    assert (result[0]==114).all()
    assert (result[30,30]==[255,0,0]).all()


@pytest.mark.parametrize('box',[[30,0,40,5],[1,1,0,3],[0,0,float('nan'),4],[0,0,0,4]])
def test_invalid_crops(box):
    with pytest.raises(ValueError): crop(Image.new('RGB',(20,10)),box)


def test_exif_orientation(tmp_path):
    path=tmp_path/'oriented.jpg'
    im=Image.new('RGB',(20,10),'red'); exif=im.getexif(); exif[274]=6
    im.save(path,exif=exif)
    assert rgb(path,(10,20)).size==(10,20)
    with pytest.raises(ValueError): rgb(path,(20,10))


def records():
    return [{'source_key':str(i),'source_sha256':f's{i}','pixels_sha256':f'p{i}','split':s,'group':f'g{i}'} for i,s in enumerate(['train','val','test'])]


@pytest.mark.parametrize('field',['source_key','source_sha256','pixels_sha256','group'])
def test_cross_split_leakage_rejected(field):
    rows=records(); rows[1][field]=rows[0][field]
    with pytest.raises(ValueError): check_leakage(rows)


def test_official_test_proxy_group_overlap_is_not_dropped():
    rows=records(); rows[2]['group']=rows[0]['group']
    check_leakage(rows)


def test_one_to_one_highest_iou_and_threshold_inclusive():
    gt=[[0,0,10,10],[20,0,30,10]]
    pred=[[0,0,9,10],[0,0,10,10],[20,0,25,10],[50,50,60,60]]
    result=match_boxes(pred,gt)
    assert result==[(1,0,1.),(2,1,.5)]
    assert len({x[0] for x in result})==len(result)==len({x[1] for x in result})
    assert match_boxes([],gt)==[]


def test_matching_is_class_agnostic_and_ties_stable():
    detections=[{'class':2,'box':[0,0,10,10]},{'class':0,'box':[0,0,10,10]}]
    gt=[{'class':0,'box':[0,0,10,10]}]
    assert match_boxes([x['box'] for x in detections],[x['box'] for x in gt])==[(0,0,1.)]


def test_ab_identity_rejects_box_movement_filtering_reorder():
    a=[{'detection_id':0,'xyxy':[0,0,10,10]},{'detection_id':1,'xyxy':[1,1,9,9]}]
    b=copy.deepcopy(a); b[0]['class']=2
    assert_same_boxes(a,b)
    for bad in [b[:1],b[::-1]]:
        with pytest.raises(ValueError): assert_same_boxes(a,bad)
    b[0]['xyxy'][0]=.1
    with pytest.raises(ValueError): assert_same_boxes(a,b)


def test_main_metric_denominator_and_recall():
    result=metrics([0,0,1,2,2],[0,2,0,0,2])
    assert result['false_ripe_count']==2 and result['nonripe_denominator']==3
    assert result['false_ripe_rate']==2/3 and result['ripe_recall']==.5
    assert result['confusion_matrix_rows_gt_columns_prediction']==[[1,0,1],[1,0,0],[1,0,1]]


def test_phash_identical_images():
    arr=np.random.default_rng(1).integers(0,256,(50,80,3),dtype=np.uint8)
    assert phash(Image.fromarray(arr))==phash(Image.fromarray(arr.copy()))


def test_actual_manifest_membership_mapping_and_provenance():
    here=Path(__file__).resolve().parent
    path=here/'data_v3/manifest.json'
    if not path.exists(): pytest.skip('Preparation not complete')
    manifest=read(path)
    check_leakage(manifest['images'])
    assert len(manifest['official_test_ids'])==73
    assert {i['source_key'] for i in manifest['images'] if i['split']=='test'}==set(manifest['official_test_ids'])
    assert manifest['v41_excluded_count']==11
    assert len(manifest['excluded_source_images'])==4
    assert [i['source_key'] for i in manifest['excluded_near_duplicate_images']]==['train:238']
    assert 'train:238' not in {i['source_key'] for i in manifest['images']}
    assert not ({i['source_sha256'] for i in manifest['images']} & {i['source_sha256'] for i in manifest['excluded_source_images']})
    images={i['source_key']:i for i in manifest['images']}
    for obj in manifest['objects']:
        assert obj['class_name']==CLASSES[obj['class_id']]
        assert obj['split']==images[obj['source_key']]['split']
        assert obj['source_sha256']==images[obj['source_key']]['source_sha256']
        assert obj['source_path'].startswith('laboro_little/')


def test_actual_ab_artifacts_use_identical_boxes_and_pairs():
    here=Path(__file__).resolve().parent
    for split in ['val','test']:
        path=here/f'runs/cnn_v1/evaluation_{split}/predictions.json'
        if not path.exists(): continue
        predictions=read(path); cache=read(path.parents[1]/f'yolo_{split}.json')
        assert len(predictions)==len(cache['images'])
        for a,b in zip(cache['images'],predictions,strict=True):
            assert a['source_key']==b['source_key']
            assert_same_boxes(a['detections'],b['detections'])
        m=read(path.parent/'metrics.json')
        assert m['A']['n']==m['B']['n']==m['matched_pairs']
        assert m['detections']==m['matched_pairs']+m['unmatched_detections']
        assert m['CNN_GT_diagnostic']['n']==m['matched_pairs']+m['missed_gt']
