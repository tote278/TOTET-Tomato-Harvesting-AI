from copy import deepcopy
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from harvest_ai.v4.catalog import Catalog, prepare_v2, write_json, digest
from harvest_ai.v4.store import PairStore
from harvest_ai.v4.pipeline import FruitFirstEpisode, ReplayClock, replay
from harvest_ai.v4.tests.fixtures import catalog, event, changed


@pytest.fixture
def setup(tmp_path):
    cat=catalog(tmp_path/'catalog'); store=PairStore(cat, tmp_path/'reviews')
    return cat, store


def submit(store, e):
    store.save(e); return store.get(e['event_id'])


def episode(cat, e):
    clock=ReplayClock()
    return FruitFirstEpisode(cat, e['fruit_id'], e['review_episode_id'], reference_utc=cat.frames['F1']['captured_utc'], clock=clock), clock


def test_no_default_verdict_is_saved(setup):
    cat, store=setup; e=event(cat); e['association']=''
    with pytest.raises(ValueError):store.save(e)
    assert store.events()==[]


def test_save_restart_revision_and_export_import(setup, tmp_path):
    cat, store=setup; e=event(cat); store.save(e)
    assert PairStore(cat, store.root).get(e['event_id'])==e
    corrected=changed(e,event_id=str(uuid4()),supersedes=e['event_id'],notes='SYNTHETIC correction')
    store.save(corrected)
    assert len(store.events())==2
    assert store.heads()[0]['notes']=='SYNTHETIC correction'
    copy=PairStore(cat,tmp_path/'copy'); copy.import_events(store.export())
    assert copy.events()==store.events()
    assert copy.import_events(store.export())['created']==0


def test_duplicate_conflicting_and_fork_events_rejected(setup):
    cat, store=setup; e=event(cat); store.save(e)
    for bad in [e,changed(e,notes='conflict'),changed(e,event_id=str(uuid4()))]:
        with pytest.raises(ValueError):store.save(bad)
    child=changed(e,event_id=str(uuid4()),supersedes=e['event_id']); store.save(child)
    with pytest.raises(ValueError):store.save(changed(child,event_id=str(uuid4())))
    assert len(store.events())==2


@pytest.mark.parametrize('field,value',[('source_sha256','0'*64),('catalog_sha256','0'*64),('protocol_sha256','0'*64),
    ('association','VERIFIED'),('gt_status','VERIFIED_GT'),('annotation_status','APPROVED'),('execution_authorized',True),('READY_FOR_CUT',True)])
def test_wrong_bindings_and_approval_claims_rejected(setup, field, value):
    cat,store=setup
    with pytest.raises(ValueError):store.save(changed(event(cat),**{field:value}))
    assert store.events()==[]


@pytest.mark.parametrize('field,value', [('fruit_bbox',[0,0,999,999]),('fruit_bbox',[0,0,float('nan'),3]),
    ('attachment',dict(status='OCCLUDED',xy=[1,2],evidence='hidden')),
    ('pedicel',dict(part_type='individual_pedicel',visibility='OCCLUDED',segments=[[[1,2],[3,4]]],evidence='hidden'))])
def test_invalid_or_occluded_geometry_rejected(setup,field,value):
    cat, store=setup
    with pytest.raises(ValueError):store.save(changed(event(cat),**{field:value}))


def test_source_and_committed_event_corruption_fail_closed(setup):
    cat,store=setup; e=event(cat); store.save(e)
    path=next(store.directory.glob('batch-*/event-*.json')); path.write_text('{}')
    with pytest.raises(ValueError):store.events()
    (cat.root/cat.frames['F1']['source']['path']).write_bytes(b'CORRUPT')
    with pytest.raises(ValueError):Catalog(cat.path,allow_synthetic=True)


def test_traversal_duplicate_frames_and_splits_rejected(setup):
    cat,_=setup
    for mutate in [lambda v:v['frames'][0]['source'].update(path='../outside.png'),
                   lambda v:v['frames'].append(deepcopy(v['frames'][0])),
                   lambda v:v['frames'][1]['source'].update(current_split='train'),
                   lambda v:v['frames'][0]['source'].update(path='CON'),
                   lambda v:v['frames'][0]['source'].update(path='x:ads')]:
        value=deepcopy(cat.value); mutate(value); write_json(cat.root/'bad.json',value)
        with pytest.raises(ValueError):Catalog(cat.root/'bad.json',allow_synthetic=True)
        (cat.root/'bad.json').unlink()


def test_synthetic_never_opens_as_real_catalog(setup):
    cat,_=setup
    with pytest.raises(ValueError):Catalog(cat.path)


def test_concurrent_conflicting_saves_publish_one(setup):
    cat, store=setup; e=event(cat)
    def save(value):
        try:return store.save(value)['created']
        except ValueError:return 0
    with ThreadPoolExecutor(2) as pool:
        counts=list(pool.map(save,[e,changed(e,event_id=str(uuid4()))]))
    assert sum(counts)==1 and len(store.events())==1


def test_fruitA_to_fruitB_stops_and_no_success_after_stop(setup):
    cat,store=setup; e=event(cat); run,clock=episode(cat,e); req=run.begin(); clock.advance(0)
    wrong=changed(e,fruit_id='P001-F02'); r=run.observe(req['request_id'],wrong)
    assert r['state']=='STOP' and 'TARGET_CHANGED' in r['reasons']
    old=run.history
    assert run.observe(req['request_id'],e)['state']=='STOP' and run.history==old
    other,_=episode(cat,e); other.begin(); assert run.history==old


@pytest.mark.parametrize('status',['LOST','DIFFERENT_TARGET','UNKNOWN'])
def test_identity_not_assured_stops(setup,status):
    cat,_=setup; e=changed(event(cat),identity=status); run,clock=episode(cat,e)
    r=run.observe(run.begin()['request_id'],e)
    assert r['state']=='STOP'


def test_owned_observation_budget_ignores_caller_zero(setup):
    cat,_=setup; e=event(cat); run,clock=episode(cat,e); req=run.begin()
    previous=None
    for i in range(1,5):
        value=event(cat,i,episode=e['review_episode_id'],previous=previous)
        previous=value['event_id']; clock.value=i-1
        req=run.observe(req['request_id'],value,observation_count=0)
    assert req['state']=='STOP' and req['observation_attempts']==4


@pytest.mark.parametrize('scenario',['Y_CROSSING','NEIGHBOR_PEDICEL','LEAF_OCCLUSION','WUR_PEDUNCLE','WUR_PETIOLE','INVALID_DEPTH'])
def test_difficult_scenarios_never_become_verified_pairs_or_poses(setup,scenario):
    cat,_=setup; e=event(cat)
    if scenario=='Y_CROSSING':e.update(association='AMBIGUOUS',difficulties=['Y_CROSSING'])
    if scenario=='NEIGHBOR_PEDICEL':e['association']='NEIGHBOR_PEDICEL'
    if scenario=='LEAF_OCCLUSION':
        e.update(association='UNKNOWN',attachment=dict(status='OCCLUDED',xy=None,evidence='SYNTHETIC leaf'),
            pedicel=dict(part_type='unresolved',visibility='OCCLUDED',segments=[],evidence='SYNTHETIC hidden'),difficulties=['LEAF_OCCLUSION'])
    if scenario.startswith('WUR_'):e['pedicel']['part_type']=scenario[4:].lower()
    run,clock=episode(cat,e)
    r=run.observe(run.begin()['request_id'],e,depth_status='INVALID' if scenario=='INVALID_DEPTH' else 'UNKNOWN')
    assert r['state'] in ('REQUEST_NEW_OBSERVATION','STOP','BLOCKED_DATA_OR_CALIBRATION')
    assert r['pair_status']!='VERIFIED' and r['gt_status']=='UNVERIFIED'
    assert r['proposed_pose'] is None and not r['execution_authorized'] and not r['READY_FOR_CUT']
    if scenario in ('Y_CROSSING','NEIGHBOR_PEDICEL','WUR_PEDUNCLE','WUR_PETIOLE'):assert r['state']=='STOP'
    if scenario=='INVALID_DEPTH':assert r['geometry_interface']['status']=='BLOCKED_DEPTH_INVALID'


def test_ripeness_and_morphology_rechecked_each_view(setup):
    cat,_=setup
    for maturity in ('HALF_RIPE_OBSERVED','UNRIPE_OBSERVED','UNKNOWN'):
        e=changed(event(cat),ripeness=maturity); run,clock=episode(cat,e)
        r=run.observe(run.begin()['request_id'],e)
        assert r['state']!='OFFLINE_CANDIDATE_FOR_REVIEW' and 'MATURITY' in ' '.join(r['v4_reasons'])
    e=changed(event(cat),morphology='ROUND_OR_OTHER'); run,_=episode(cat,e)
    assert run.observe(run.begin()['request_id'],e)['state']=='STOP'


def test_capture_timeout_and_budget_owned_by_unmodified_v2(setup):
    cat,_=setup; e=event(cat); run,clock=episode(cat,e); run.begin(); clock.advance(10)
    assert 'CAPTURE_TIMEOUT' in run.poll()['reasons']
    run,clock=episode(cat,e); req=run.begin()
    for _ in range(4):req=run.capture_failed(req['request_id'],'SYNTHETIC capture failure')
    assert req['state']=='STOP' and req['observation_attempts']==4


def test_replay_from_committed_reviews_with_cross_view_chain(setup):
    cat,store=setup; first=event(cat); store.save(first)
    second=event(cat,2,first['review_episode_id'],first['event_id']); store.save(second)
    trace=replay(store,first['review_episode_id'])
    assert len(trace['observations'])==2
    assert trace['observations'][-1]['pair_status']=='HUMAN_OBSERVED_PROTOCOL_PENDING'
    assert trace['summary']['verified_gt_count']==0 and not trace['execution_authorized']


def test_cross_view_identity_requires_previous_bound_event(setup):
    cat,store=setup; a=event(cat); store.save(a)
    b=event(cat,2,a['review_episode_id'],str(uuid4()))
    with pytest.raises(ValueError):store.save(b)
    b['previous_event_id']=a['event_id']; store.save(b)
    assert len(store.events())==2


def test_restart_does_not_resume_old_live_episode(setup):
    cat,store=setup; e=event(cat); store.save(e)
    one=replay(store,e['review_episode_id']); two=replay(store,e['review_episode_id'])
    assert one['episode_id']!=two['episode_id']
    assert store.events()==[e]


def test_missing_capture_timestamp_blocks_replay_without_inventing_clock(setup):
    cat,store=setup
    value=deepcopy(cat.value); value['frames'][0]['captured_utc']=None
    write_json(cat.root/'no-time.json',value); cat=Catalog(cat.root/'no-time.json',allow_synthetic=True)
    store=PairStore(cat,store.root); e=event(cat); store.save(e)
    result=replay(store,e['review_episode_id'])
    assert result['state']=='BLOCKED_DATA_OR_CALIBRATION' and 'TIMESTAMP' in result['reasons'][0]


def test_prepare_v2_keeps_source_and_annotations_unchanged(tmp_path):
    from harvest_ai.v2.import_rgb import import_images
    from PIL import Image
    source=tmp_path/'SYNTHETIC-input'; source.mkdir(); Image.new('RGB',(80,40)).save(source/'x.png')
    bundle=tmp_path/'SYNTHETIC-bundle'; import_images(source,bundle,data_kind='SYNTHETIC_TEST')
    before={str(p):digest(p) for p in bundle.rglob('*') if p.is_file()}
    target=tmp_path/'prepared'; prepare_v2(bundle,target,allow_synthetic=True)
    cat=Catalog(target/'catalog.json',allow_synthetic=True)
    assert len(cat.frames)==1 and cat.value['parent_v2'] is not None
    assert {str(p):digest(p) for p in bundle.rglob('*') if p.is_file()}==before
    assert all(not f['predictions'] for f in cat.frames.values())
    with pytest.raises(ValueError):prepare_v2(bundle,target,allow_synthetic=True)


def test_recheck_cannot_relax_ambiguous_association_stop(setup):
    cat,_=setup; e=changed(event(cat),association='AMBIGUOUS',review_status='NEEDS_RECHECK')
    run,_=episode(cat,e)
    assert run.observe(run.begin()['request_id'],e)['state']=='STOP'


def test_recheck_progress_dominates_other_fruit_observations_on_same_frame(setup):
    cat,store=setup; a=event(cat); a['review_status']='NEEDS_RECHECK'; store.save(a)
    # A second explicitly selected fruit is a different review episode, not image approval.
    b=changed(event(cat),fruit_id='P001-F02'); store.save(b)
    assert store.progress()['frame_status']['F1']=='NEEDS_RECHECK'


def test_review_episode_cannot_switch_target_in_store(setup):
    cat,store=setup; a=event(cat); store.save(a)
    b=event(cat,2,a['review_episode_id'],a['event_id']); b['fruit_id']='P001-F02'
    with pytest.raises(ValueError):store.save(b)
    assert len(store.events())==1


def test_replay_after_correction_retains_original_identity_evidence(setup):
    cat,store=setup; a=event(cat); store.save(a)
    b=event(cat,2,a['review_episode_id'],a['event_id']); store.save(b)
    corrected=changed(a,event_id=str(uuid4()),supersedes=a['event_id'],notes='SYNTHETIC corrected')
    store.save(corrected)
    assert replay(store,a['review_episode_id'])['observations'][-1]['state']=='REQUEST_NEW_OBSERVATION'


def test_cached_prediction_import_pins_exact_frame_and_does_not_supply_verdict(tmp_path):
    from harvest_ai.v2.import_rgb import import_images
    from harvest_ai.v2.validator import load_json
    from PIL import Image
    source=tmp_path/'SYNTHETIC-input'; source.mkdir(); Image.new('RGB',(80,40)).save(source/'x.png')
    bundle=tmp_path/'SYNTHETIC-bundle'; import_images(source,bundle,data_kind='SYNTHETIC_TEST')
    frame=load_json(bundle/'manifest.json')['frames'][0]
    predictions=tmp_path/'predictions.json'
    row=dict(frame_id=frame['frame_id'],source_sha256=frame['rgb']['sha256'],predictions=[
        dict(prediction_id='prediction-1',candidate_id='candidate-1',bbox=[5,5,20,35],class_name='l_fully_ripened',confidence=.999,model_sha256='1'*64)])
    write_json(predictions,dict(schema='totet.v4.cached_fruit_predictions_v1',frames=[row]))
    path=prepare_v2(bundle,tmp_path/'prepared',allow_synthetic=True,predictions=predictions)
    cat=Catalog(path,allow_synthetic=True)
    assert cat.value['frames'][0]['predictions']==row['predictions']
    store=PairStore(cat,tmp_path/'reviews'); assert store.events()==[]
    bad=load_json(predictions); bad['frames'][0]['source_sha256']='0'*64
    write_json(tmp_path/'bad-predictions.json',bad)
    with pytest.raises(ValueError):prepare_v2(bundle,tmp_path/'wrong',allow_synthetic=True,predictions=tmp_path/'bad-predictions.json')


def test_mutated_in_memory_catalog_fails_binding_check(setup):
    cat,store=setup
    cat.value['frames'][0]['source']['license']='MUTATED'
    with pytest.raises(ValueError):store.events()


def test_duplicate_frame_and_stale_timestamp_cannot_report_accepted_pair(setup):
    cat,_=setup; a=event(cat); run,clock=episode(cat,a); first=run.observe(run.begin()['request_id'],a)
    b=changed(a,event_id=str(uuid4()),previous_event_id=a['event_id']); clock.advance(1)
    last=run.observe(first['request_id'],b)
    assert last['state']=='BLOCKED_DATA_OR_CALIBRATION' and last['pair_status']=='UNKNOWN'
    run,clock=episode(cat,a); req=run.begin(); clock.advance(1)
    a=changed(a,previous_event_id=None)
    # F1 timestamp corresponds to elapsed zero, so this is stale relative to a later capture request.
    req=run.capture_failed(req['request_id'],'SYNTHETIC failure'); clock.advance(1)
    r=run.observe(req['request_id'],a)
    assert 'STALE_OR_FUTURE_TIMESTAMP' in r['reasons'] and r['pair_status']=='UNKNOWN'


def test_one_fruit_attestation_required(setup):
    cat,store=setup; e=event(cat); e['single_fruit_attestation']=False
    with pytest.raises(ValueError):store.save(e)


def test_full_frame_roi_cannot_be_treated_as_one_selected_fruit(setup):
    cat,store=setup; e=event(cat); e['fruit_bbox']=[0,0,160,120]
    with pytest.raises(ValueError):store.save(e)


def test_target_switch_after_first_accepted_view_is_absorbing_stop(setup):
    cat,_=setup; first=event(cat); run,clock=episode(cat,first)
    request=run.observe(run.begin()['request_id'],first)
    assert request['state']=='REQUEST_NEW_OBSERVATION'
    second=event(cat,2,first['review_episode_id'],first['event_id']); second['fruit_id']='P001-F02'; clock.advance(1)
    stopped=run.observe(request['request_id'],second)
    assert stopped['state']=='STOP' and 'TARGET_CHANGED' in stopped['reasons']
    old=run.history; assert run.poll()==stopped and run.history==old


def test_cli_check_and_replay_are_offline_and_refuse_output_overwrite(setup,tmp_path,monkeypatch,capsys):
    import sys
    from harvest_ai.v4 import cli
    cat,store=setup; e=event(cat); store.save(e)
    monkeypatch.setattr(cli,'Catalog',lambda path:cat)
    monkeypatch.setattr(sys,'argv',['v4','check','--catalog',str(cat.path),'--review-root',str(store.root)])
    cli.main(); assert json.loads(capsys.readouterr().out)['verified_gt_count']==0
    output=tmp_path/'trace.json'
    argv=['v4','replay','--catalog',str(cat.path),'--review-root',str(store.root),'--review-episode',e['review_episode_id'],'--output',str(output)]
    monkeypatch.setattr(sys,'argv',argv); cli.main()
    assert not json.loads(output.read_text())['execution_authorized']
    before=digest(output)
    with pytest.raises(SystemExit):cli.main()
    assert digest(output)==before


def test_server_check_only_does_not_start_listener_or_create_events(setup,monkeypatch,capsys):
    import sys
    from harvest_ai.v4 import server
    cat,store=setup
    monkeypatch.setattr(server,'Catalog',lambda path,allow_synthetic:cat)
    monkeypatch.setattr(sys,'argv',['server','--catalog',str(cat.path),'--review-root',str(store.root),'--check-only'])
    server.main(); result=json.loads(capsys.readouterr().out)
    assert result['status']=='PASS_CHECK_ONLY' and not result['model_loaded']
    assert not store.directory.exists()


def test_missing_one_fruit_attestation_is_not_inferred(setup):
    cat,store=setup; e=event(cat); e.pop('single_fruit_attestation')
    with pytest.raises(ValueError):store.save(e)


def test_prepare_normalizes_known_exif_timezone_without_inventing_time(tmp_path):
    from harvest_ai.v2.import_rgb import import_images
    from PIL import Image
    source=tmp_path/'SYNTHETIC-input'; source.mkdir(); exif=Image.Exif()
    exif[36867]='2026:11:08 07:00:00'; exif[36881]='+07:00'
    Image.new('RGB',(80,40)).save(source/'x.jpg',exif=exif)
    bundle=tmp_path/'SYNTHETIC-bundle'; import_images(source,bundle,data_kind='SYNTHETIC_TEST')
    path=prepare_v2(bundle,tmp_path/'prepared',allow_synthetic=True)
    assert Catalog(path,allow_synthetic=True).value['frames'][0]['captured_utc']=='2026-11-08T00:00:00Z'


def test_replay_observation_binding_and_evidence_sha_match_committed_file(setup):
    cat,store=setup; e=event(cat); store.save(e)
    result=replay(store,e['review_episode_id'])['observations'][0]
    path=next(store.directory.glob('batch-*/event-*.json'))
    assert result['observation_artifact_sha256']==digest(path)
    assert result['observation_binding']['frame_id']=='F1'
    assert result['observation_binding']['source_sha256']==cat.frames['F1']['source']['sha256']
