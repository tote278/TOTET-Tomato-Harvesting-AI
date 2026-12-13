"""Synthetic tests and a guarded validation-only integration check."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import confirmation_gates as g


def row(cls=0,gt=0,score=.8,cnn=0,prob=.9,identity=0):
    return {'detection_id':identity,'xyxy':[1,2,11,12],'class_id':cls,'gt':gt,
            'score':score,'cnn_class_id':cnn,'cnn_ripe_probability':prob}


@pytest.mark.parametrize('method',['A','B','C'])
def test_no_promotion_nonripe_and_no_input_mutation(method):
    rows=[row(cls=1,cnn=0,prob=1),row(cls=2,cnn=0,prob=1,identity=1)]
    old=copy.deepcopy(rows)
    assert g.decisions(rows,method,0)==[1,2]
    assert rows==old


def test_rejection_remains_in_recall_denominator():
    rows=[row(score=.9),row(score=.3,identity=1),row(cls=2,identity=2),row(gt=2,identity=3)]
    result=g.score(rows,'B',.8,missed_ripe=1)
    assert result['ripe_denominator_matched']==3
    assert result['confirmed_true_ripe']==1
    assert result['ripe_recall_matched']==1/3
    assert result['ripe_recall_all_gt']==1/4
    assert result['needs_reobservation_true_ripe']==1
    assert result['nonripe_denominator_matched']==1


def test_cnn_argmax_required_even_when_ripe_probability_exceeds_threshold():
    assert g.decisions([row(cnn=1,prob=.4)],'C',.3)==[g.REOBS]
    assert g.decisions([row(cnn=0,prob=.6)],'C',.6)==[0]
    assert g.decisions([row(cnn=0,prob=.6)],'C',.60001)==[g.REOBS]


def test_unmatched_confirmations_and_coverage():
    rows=[row(gt=None,score=.3),row(gt=0,score=.9,identity=1),row(cls=2,gt=2,identity=2)]
    a=g.score(rows,'A'); b=g.score(rows,'B',.8)
    assert a['confirmed_ripe_unmatched']==1 and b['confirmed_ripe_unmatched']==0
    assert b['classification_coverage_all_boxes']==2/3
    assert b['classification_coverage_matched']==1


def test_brackets_not_called_equivalent():
    low=g.score([row(),row()], 'B',1)
    high=g.score([row(),row()], 'B',0)
    c=g.score([row(),row(cnn=1)],'C')
    result=g.comparator(c,{0:low,2:high})
    assert result['comparison']=='bracket_only_not_equivalent'
    assert result['B_lower_recall']['confirmed_true_ripe']==0
    assert result['B_higher_recall']['confirmed_true_ripe']==2
    assert 'B_exact' not in result


def test_matching_by_id_allows_shuffled_cnn_and_rejects_mutation():
    a={'detection_id':7,'xyxy':[1,2,11,12],'class_id':0,'score':.8}
    b={'detection_id':3,'xyxy':[5,6,10,12],'class_id':2,'score':.7}
    original=[{'source_key':'train:9','source_sha256':'s','detections':[a,b]}]
    cnn=[dict(original[0],detections=[dict(b,cnn_class_id=0,cnn_probabilities=[.8,.1,.1]),dict(a,cnn_class_id=0,cnn_probabilities=[.8,.1,.1])])]
    rows=g.validate_join(original,cnn,[])
    for method in ['A','B','C']:
        assert len(g.decisions(rows,method))==len(rows)==2
    assert [r['xyxy'] for r in rows]==[a['xyxy'],b['xyxy']]
    cnn[0]['detections'][0]['xyxy']=[0,0,1,1]
    with pytest.raises(ValueError,match='changed'): g.validate_join(original,cnn,[])


@pytest.mark.parametrize('key',['test:9','train:185','train:226','train:242','train:187'])
def test_forbidden_test_v41_membership(key):
    images=[{'source_key':key,'source_sha256':'s','detections':[]}]
    with pytest.raises(ValueError): g.validate_join(images,images,[])


@pytest.mark.parametrize('path',['runs/cnn_v1/yolo_test.json','runs/cnn_v1/evaluation_test/metrics.json',
    'data_v3/manifest.json','../../laboro_little/annotations/test.json','../../harvest_ai/v41/catalog.json'])
def test_reader_denies_before_open(tmp_path,path,monkeypatch):
    def denied(*args,**kwargs): pytest.fail('Attempted file access before allowlist validation')
    monkeypatch.setattr(Path,'read_bytes',denied)
    with pytest.raises(ValueError,match='denied'): g.ValidationReader(tmp_path).get(path)


def test_actual_validation_load_no_official_test_open(monkeypatch):
    original=Path.read_bytes; accessed=[]
    def guarded(path):
        path=path.resolve()
        forbidden=('evaluation_test','yolo_test.json','laboro_little/test','annotations/test.json','data_v3/manifest.json','/v41/')
        assert not any(s in path.as_posix() for s in forbidden)
        accessed.append(path)
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',guarded)
    reader=g.ValidationReader()
    rows,previous,locked,missed=g.load_validation(reader)
    assert len(rows)==1496 and previous['matched_pairs']==910
    a=g.score(rows,'A')
    assert (a['confirmed_true_ripe'],a['confirmed_nonripe'])==(175,15)
    for method in ['A','B','C']:
        output=g.decisions(rows,method,.8)
        assert len(output)==1496
        assert all(not (r['class_id']!=0 and p==0) for r,p in zip(rows,output))
    assert set(reader.access)<=g.ALLOWED
    assert len(accessed)==len(reader.access)


def test_reject_all_endpoint_retains_every_box():
    rows=[row(score=1,prob=1),row(cls=1,identity=1)]
    for method in ['B','C']:
        endpoint=max(g.thresholds(rows,method))
        assert g.decisions(rows,method,endpoint)==[g.REOBS,1]


def test_saved_run_keeps_same_boxes_and_rejections_in_denominators():
    run=g.HERE/'runs/gates_val_v1'
    if not (run/'summary.json').exists(): pytest.skip('Run not complete')
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    saved=json.loads((run/'selected_predictions.json').read_text(encoding='utf-8'))
    source=g.ValidationReader().json(g.OLD+'yolo_val.json')
    original={(im['source_key'],d['detection_id']):d for im in source['images'] for d in im['detections']}
    assert len(saved)==len(original)==1496
    assert len({(r['source_key'],r['detection_id']) for r in saved})==1496
    for r in saved:
        assert r['xyxy']==original[(r['source_key'],r['detection_id'])]['xyxy']
        for method in ['A','B','C']:
            if r['class_id']!=0: assert r[method]==g.CLASSES[r['class_id']]
            elif method!='A': assert r[method] in ['fully_ripe','NEEDS_REOBSERVATION']
    for point in [summary['A']]+summary['B_points']+summary['C_points']:
        assert point['boxes']==1496 and point['matched_pairs']==910
        assert point['ripe_denominator_matched']==189 and point['ripe_denominator_all_gt']==200
        assert point['nonripe_denominator_matched']==721
        assert point['confirmed_true_ripe']<=175
    for comparison in summary['comparisons']:
        if comparison['comparison']=='exact':
            assert comparison['C']['confirmed_true_ripe']==comparison['B_exact']['confirmed_true_ripe']
