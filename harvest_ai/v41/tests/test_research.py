"""Synthetic-only regression for research provenance and observation boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import pytest
from harvest_ai.v4.catalog import digest, write_json
from harvest_ai.v4.tests.fixtures import catalog, event
from harvest_ai.v4.pipeline import replay
from harvest_ai.v41.research import prepare, ResearchCatalog, ResearchStore, evaluation_status


@pytest.fixture
def env():
    with tempfile.TemporaryDirectory(prefix='SYNTHETIC-V41-') as tmp:
        root=Path(tmp); old=catalog(root/'source'); rows=[]
        for f in list(old.frames.values())[:2]:
            rows.append(dict(case_id=f['frame_id'],source_id='SYNTHETIC',
                source_path='source/'+f['source']['path'],source_sha256=f['source']['sha256'],
                source_split='train',existing_derivative_memberships=[{'split':'train','task':'detect'}],
                historical_derivative_memberships=[{'split':'val','task':'detect'}],
                oriented_dimensions=[f['width'],f['height']],source_image_id=None,
                attribution=dict(title='SYNTHETIC',creator='QA',url='https://example.invalid/fixture',
                    license='SYNTHETIC_NOT_A_DATASET',license_url='https://example.invalid/fixture')))
        write_json(root/'metadata.json',{'cases':rows})
        plan=dict(schema='totet.v41.research_plan_v1',data_kind='SYNTHETIC_TEST',
            metadata=[dict(path='metadata.json',sha256=digest(root/'metadata.json'))],
            selections=[dict(metadata='metadata.json',kind='EC',id=f'F{i}') for i in (1,2)])
        yield root,plan


def ready(env):
    root,plan=env
    p=prepare(plan,root/'output',source_root=root,allow_synthetic=True)
    cat=ResearchCatalog(p,source_root=root,allow_synthetic=True)
    return cat,ResearchStore(cat,root/'reviews')


def test_import_exact_bytes_and_holdout(env):
    cat,store=ready(env)
    for frame in cat.frames.values():
        assert digest(cat.root/frame['source']['path'])==frame['source']['sha256']
        assert frame['source']['current_split']=='train'
        assert frame['source']['historical_splits']==['val']
        assert 'TRAINING_NOT_APPROVED' in frame['source']['source_ref']
    assert set(store.progress()['frame_status'].values())=={'PENDING_REVIEW'}
    assert store.events()==[]
    assert not store.directory.exists()


@pytest.mark.parametrize('mutation',['source_sha','metadata_sha','rights','traversal','duplicate','alias','cross_split'])
def test_prepare_guards(env,mutation):
    root,plan=env; rows=json.loads((root/'metadata.json').read_text())['cases']
    if mutation=='source_sha':rows[0]['source_sha256']='0'*64
    if mutation=='metadata_sha':plan['metadata'][0]['sha256']='0'*64
    if mutation=='rights':rows[0]['attribution']['license']='UNKNOWN'
    if mutation=='traversal':rows[0]['source_path']='../outside.jpg'
    if mutation=='duplicate':plan['selections'].append(deepcopy(plan['selections'][0]))
    if mutation=='alias':rows[1]['source_sha256']=rows[0]['source_sha256'];rows[1]['source_path']=rows[0]['source_path']
    if mutation=='cross_split':rows[1]['source_split']='test';rows[1]['existing_derivative_memberships']=[{'split':'test','task':'detect'}]
    (root/'metadata.json').write_text(json.dumps({'cases':rows}))
    if mutation!='metadata_sha':plan['metadata'][0]['sha256']=digest(root/'metadata.json')
    with pytest.raises(ValueError):prepare(plan,root/'output',source_root=root,allow_synthetic=True)
    assert not (root/'output').exists()


def test_refuse_overwrite_and_real_namespace(env):
    cat,_=ready(env); root,plan=env
    with pytest.raises(ValueError):prepare(plan,root/'output',source_root=root,allow_synthetic=True)
    with pytest.raises(ValueError):ResearchCatalog(cat.path,source_root=root)
    plan['data_kind']='REAL_OFFLINE'
    with pytest.raises(ValueError):prepare(plan,root/'other',source_root=root)


@pytest.mark.parametrize('which',['original','copy','metadata','manifest','catalog'])
def test_corruption_fails_closed(env,which):
    cat,store=ready(env);root,_=env
    p={'original':root/'source/SYNTHETIC-view-1.png','copy':cat.root/cat.frames['F1']['source']['path'],
       'metadata':root/'metadata.json','manifest':cat.root/'research.json','catalog':cat.path}[which]
    p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):store.events()


def test_save_correction_restart_export_import(env):
    cat,store=ready(env); e=event(cat);store.save(e)
    correction=deepcopy(e);correction.update(event_id=str(uuid4()),supersedes=e['event_id'],notes='SYNTHETIC correction')
    store.save(correction)
    restarted=ResearchStore(ResearchCatalog(cat.path,source_root=env[0],allow_synthetic=True),env[0]/'reviews')
    assert len(restarted.events())==2 and restarted.heads()[0]['notes']=='SYNTHETIC correction'
    assert restarted.import_events(restarted.export())['created']==0
    assert replay(restarted,e['review_episode_id'])['state']=='BLOCKED_DATA_OR_CALIBRATION'
    assert restarted.progress()['verified_gt_count']==0


def test_no_fake_cross_view_identity(env):
    cat,store=ready(env);e=event(cat);store.save(e)
    next_view=event(cat,2,episode=e['review_episode_id'],previous=e['event_id'])
    with pytest.raises(ValueError,match='independent|cross-view'):store.save(next_view)
    assert len(store.events())==1


def test_same_fruit_id_in_new_episode_cannot_fake_cross_view_identity(env):
    cat,store=ready(env);store.save(event(cat))
    with pytest.raises(ValueError,match='fruit ID'):store.save(event(cat,2))


def test_duplicate_uuid_and_conflicting_revision(env):
    cat,store=ready(env);e=event(cat);store.save(e)
    with pytest.raises(ValueError):store.save(e)
    fork=deepcopy(e);fork['notes']='conflicting same UUID'
    with pytest.raises(ValueError):store.save(fork)
    assert len(store.events())==1


def test_synthetic_import_rejected_if_marked_real(env):
    _,store=ready(env);packet=store.export();packet['synthetic_fixture']=False
    with pytest.raises(ValueError):store.import_events(packet)


def test_new_frame_needs_new_fruit_and_pedicel_ids(env):
    cat,store=ready(env);store.save(event(cat))
    b=event(cat,2);b.update(fruit_id='F2-fruit-01',pedicel_id='F2-pedicel-01');store.save(b)
    assert len(store.heads())==2


def test_one_pedicel_cannot_be_reassigned_to_neighbor(env):
    cat,store=ready(env);a=event(cat);store.save(a)
    b=event(cat);b['fruit_id']='fruit-B'
    with pytest.raises(ValueError,match='pedicel'):store.save(b)
    b['pedicel_id']='different-pedicel';store.save(b)
    assert len(store.events())==2


@pytest.mark.parametrize('field,value',[('fruit_bbox',[0,0,160,120]),('single_fruit_attestation',False),('manual_inspection',False),('gt_status','VERIFIED_GT')])
def test_no_scope_or_gt_promotion(env,field,value):
    cat,store=ready(env);e=event(cat);e[field]=value
    with pytest.raises(ValueError):store.save(e)
    assert store.events()==[]


def test_occluded_geometry_rejected_unknown_allowed(env):
    cat,store=ready(env);e=event(cat);e['attachment']['status']='OCCLUDED'
    with pytest.raises(ValueError):store.save(e)
    e['attachment']['xy']=None;e['pedicel'].update(visibility='OCCLUDED',segments=[])
    e['association']='UNKNOWN';e['pedicel_id']=None;store.save(e)
    assert store.heads()[0]['association']=='UNKNOWN'


def test_evaluation_has_no_fake_metrics():
    value=evaluation_status()
    assert len(value['metrics'])==7
    assert all(m['status']=='NOT_EVALUATED' and m['value'] is None for m in value['metrics'])
    assert value['training_authorized'] is False and value['verified_gt_count']==0


def test_mendeley_family_duplicate_rejected_even_different_bytes(env):
    root,plan=env;rows=json.loads((root/'metadata.json').read_text())['cases']
    import shutil
    for i,r in enumerate(rows):
        dest=root/f'mendeley_dataset{i+1}';dest.mkdir()
        name='img (128).jpg'
        shutil.copyfile(root/r['source_path'],dest/name)
        r['source_path']=f'mendeley_dataset{i+1}/{name}'
    (root/'metadata.json').write_text(json.dumps({'cases':rows}))
    plan['metadata'][0]['sha256']=digest(root/'metadata.json')
    with pytest.raises(ValueError,match='family'):prepare(plan,root/'output',source_root=root,allow_synthetic=True)


def test_catalog_ram_mutation_rejected(env):
    cat,store=ready(env);cat.research['records'][0]['source_split']='test'
    with pytest.raises(ValueError):store.events()


def test_wrong_source_dimensions_fail_without_publication(env):
    root,plan=env;rows=json.loads((root/'metadata.json').read_text())['cases']
    rows[0]['oriented_dimensions']=[80,60]
    (root/'metadata.json').write_text(json.dumps({'cases':rows}))
    plan['metadata'][0]['sha256']=digest(root/'metadata.json')
    with pytest.raises(ValueError,match='dimensions'):prepare(plan,root/'output',source_root=root,allow_synthetic=True)
    assert not (root/'output').exists()


def test_research_http_save_export_restart_and_guard(env):
    import threading
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    from harvest_ai.v4.server import make_server
    cat,store=ready(env);server=make_server(store,0);thread=threading.Thread(target=server.serve_forever);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    def post(e):
        return urlopen(Request(base+'/api/events',data=json.dumps(e).encode(),headers={
            'Content-Type':'application/json','Origin':base,'X-V4-Token':server.token}),timeout=5)
    try:
        e=event(cat)
        with post(e) as response:assert response.status==201
        with urlopen(base+'/api/export') as response:assert len(json.load(response)['events'])==1
        b=event(cat,2,episode=e['review_episode_id'],previous=e['event_id'])
        with pytest.raises(HTTPError):post(b)
    finally:server.shutdown();server.server_close();thread.join()
    restarted=ResearchStore(ResearchCatalog(cat.path,source_root=env[0],allow_synthetic=True),env[0]/'reviews')
    assert len(restarted.events())==1


def test_check_only_launcher_never_opens_listener(env,monkeypatch,capsys):
    cat,_=ready(env)
    from harvest_ai.v41 import server
    monkeypatch.setattr(server,'ResearchCatalog',lambda _:cat)
    monkeypatch.setattr(server,'ResearchStore',lambda c:ResearchStore(c,env[0]/'server-reviews'))
    monkeypatch.setattr(server,'make_server',lambda *a,**k:(_ for _ in ()).throw(AssertionError('listener opened')))
    monkeypatch.setattr('sys.argv',['server','--catalog',str(cat.path),'--check-only'])
    server.main()
    assert 'PASS_CHECK_ONLY' in capsys.readouterr().out
