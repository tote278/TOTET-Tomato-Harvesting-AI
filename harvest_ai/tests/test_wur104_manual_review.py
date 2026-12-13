"""Synthetic manual observations only; never writes to the real reviewer store."""
import copy
import importlib
import json
import tempfile
import unittest
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4


def fixture_queue():
    binding=dict(source_sha256='a'*64,input_sha256='b'*64,label_sha256='c'*64,
                 FP32_raw_sha256='d'*64,HEF_A_raw_sha256='e'*64,HEF_B_raw_sha256='f'*64,
                 models=dict(pt='1'*64,onnx='2'*64,hef='3'*64),source_artifacts={'protocol.json':'4'*64})
    pred=dict(system='HEF_B',image_id=124,prediction_index=0,class_id=3,class_name='petiole',
              confidence=.7,bbox_xyxy_source_px=[1,1,9,9],saved_assignment='FP_RELATIVE_TO_PUBLISHED_GT',
              published_annotation_reference_id=None,saved_IoU=None)
    cases=[dict(case_id='synthetic-gt-124',case_type='PUBLISHED_STRUCTURAL_GT',image_id=124,
                annotation_id=21911,class_id=3,class_name='petiole',task='detect',GT_bbox_xywh=[1,1,8,8],
                points={},tags=['BOTH_MISS'],priority_rank=1,provenance=binding,status='PENDING_REVIEW',READY_FOR_CUT=False),
           dict(case_id='synthetic-image-632',case_type='NO_PUBLISHED_STRUCTURAL_GT',image_id=632,
                annotation_id=None,class_id=None,class_name='structural',task='detect',GT_bbox_xywh=None,
                points={},tags=['NO_PUBLISHED_STRUCTURAL_GT'],priority_rank=2,provenance=binding,status='PENDING_REVIEW',READY_FOR_CUT=False)]
    import hashlib
    for c in cases:c['case_sha256']=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    images={str(i):dict(image_id=i,width=16,height=16,rgb_url=f'rgb/image{i}.png',group_proxy='SYNTHETIC_GROUP',
              gt=[dict(id=21911,class_id=3,class_name='petiole',bbox=[1,1,8,8])] if i==124 else [],
              predictions={s:[pred] if s=='HEF_B' and i==124 else [] for s in ('FP32_PT_A','HEF_A','FP32_PT_B','HEF_B')}) for i in (124,632)}
    return dict(schema='wur104_human_review_queue_v1',synthetic_fixture=True,cases=cases,images=images,
                summary=dict(case_count=2),provenance_sha256='5'*64,
                provenance=dict(source_coco_sha256='6'*64,original_protocol_sha256='7'*64,
                                source_artifacts={'protocol.json':'4'*64},models=binding['models']))


class ManualReviewStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='wur104-SYNTHETIC-');self.root=Path(self.tmp.name)
        self.queue=self.root/'review_queue.json';self.queue.write_text(json.dumps(fixture_queue()),encoding='utf-8')

    def tearDown(self):self.tmp.cleanup()

    def api(self):return importlib.import_module('harvest_ai.scripts.wur104_manual_store')

    def store(self,name='events'):
        api=self.api();catalog=api.Catalog(self.queue,fixture=True)
        return api.ReviewStore(catalog,self.root/name)

    def event(self,store,scope='BBOX',case_id='synthetic-gt-124'):
        api=self.api();case=store.catalog.cases[case_id]
        return dict(schema=api.EVENT_SCHEMA,event_id=str(uuid4()),reviewer='SYNTHETIC TEST ONLY',
                    reviewed_utc='2026-11-01T11:00:00Z',case_id=case_id,case_sha256=case['case_sha256'],
                    image_id=case['image_id'],annotation_id=case['annotation_id'],scope=scope,
                    target=store.catalog.targets(case_id,scope)[0],binding=store.catalog.binding(case_id),
                    decision=dict(visibility='UNKNOWN' if scope!='SCENE_MEMBERSHIP' else None,
                                  bbox_fit='AMBIGUOUS' if scope in ('BBOX','ANNOTATION') else None,
                                  scene_membership='UNKNOWN' if scope=='SCENE_MEMBERSHIP' else None),
                    review_status='REVIEWED',notes='Synthetic fixture, not a real verdict',
                    evidence='Synthetic pixels only',manual_inspection=True,observed_points=['B'],
                    supersedes=None,annotation_correctness='UNKNOWN',anatomical_correctness='UNKNOWN',
                    scene_independence='UNKNOWN',coverage_approval=False,READY_FOR_CUT=False)

    def test_save_load_restart_and_immutable_bytes(self):
        store=self.store();event=self.event(store);store.save(event)
        before={str(p):p.read_bytes() for p in store.directory.rglob('*.json')}
        reopened=self.store();self.assertEqual(reopened.events(),[event])
        self.assertEqual(before,{str(p):p.read_bytes() for p in store.directory.rglob('*.json')})

    def test_duplicate_and_conflicting_ID_are_rejected(self):
        store=self.store();event=self.event(store);store.save(event)
        with self.assertRaisesRegex(ValueError,'Duplicate'):store.save(event)
        altered=copy.deepcopy(event);altered['notes']='conflict'
        with self.assertRaisesRegex(ValueError,'Duplicate|conflict'):store.save(altered)
        self.assertEqual(store.events(),[event])

    def test_revision_requires_current_parent_and_keeps_old_event(self):
        store=self.store();first=self.event(store);store.save(first)
        revision=copy.deepcopy(first);revision.update(event_id=str(uuid4()),notes='Explicit synthetic revision',supersedes=first['event_id'],review_status='NEEDS_RECHECK')
        store.save(revision);self.assertEqual(len(store.events()),2)
        stale=copy.deepcopy(revision);stale['event_id']=str(uuid4())
        with self.assertRaisesRegex(ValueError,'supersed|fork|head'):store.save(stale)

    def test_wrong_case_sha_source_target_and_approval_rejected(self):
        store=self.store();good=self.event(store)
        for mutate in [lambda e:e.update(case_sha256='0'*64),lambda e:e['binding'].update(queue_sha256='0'*64),
                       lambda e:e['target'].update(bbox_xyxy_source_px=[0,0,1,1]),
                       lambda e:e.update(anatomical_correctness='CORRECT'),lambda e:e.update(coverage_approval=True),
                       lambda e:e.update(review_status='APPROVED'),lambda e:e.update(reviewer=''),
                       lambda e:e.update(event_id='../../source.json')]:
            bad=copy.deepcopy(good);mutate(bad)
            with self.assertRaises(ValueError):store.save(bad)
        self.assertEqual(store.events(),[])

    def test_import_export_idempotent_and_conflict_is_atomic(self):
        a=self.store('a');first=self.event(a);a.save(first);export=a.export()
        b=self.store('b');b.import_events(export);b.import_events(export);self.assertEqual(b.events(),[first])
        other=self.event(b,'IMAGE');bad=copy.deepcopy(first);bad['notes']='same ID different body'
        payload=copy.deepcopy(export);payload['events']=[other,bad]
        with self.assertRaises(ValueError):b.import_events(payload)
        self.assertEqual(b.events(),[first])

    def test_corrupt_committed_json_fails_closed(self):
        store=self.store();store.save(self.event(store))
        path=next(store.directory.glob('batch-*/event-*.json'));path.write_text('{broken',encoding='utf-8')
        with self.assertRaises(ValueError):self.store().events()

    def test_changed_queue_and_nonfinite_JSON_rejected(self):
        store=self.store();event=self.event(store)
        self.queue.write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'SHA|changed'):store.save(event)
        for value in ['{"x":NaN}','{"x":1,"x":2}','{bad']:
            with self.assertRaises(ValueError):self.api().strict_json(value)

    def test_scopes_do_not_promote_other_scopes_or_original_case(self):
        store=self.store();original=copy.deepcopy(store.catalog.queue)
        store.save(self.event(store,'BBOX'))
        progress=store.progress()
        self.assertEqual(progress['case_status']['BBOX']['synthetic-gt-124'],'REVIEWED')
        self.assertEqual(progress['case_status']['IMAGE']['synthetic-gt-124'],'PENDING_REVIEW')
        self.assertEqual(progress['case_status']['SCENE_MEMBERSHIP']['synthetic-gt-124'],'PENDING_REVIEW')
        self.assertEqual(store.catalog.queue,original)

    def test_synthetic_exports_cannot_enter_real_environment(self):
        store=self.store();store.save(self.event(store));export=store.export()
        export['synthetic_fixture']=False
        with self.assertRaisesRegex(ValueError,'fixture|binding'):store.import_events(export)

    def test_incomplete_staging_is_not_a_committed_review(self):
        store=self.store();pending=store.directory/('.pending-'+str(uuid4()));pending.mkdir(parents=True)
        (pending/'event-malformed.json').write_text('{partial')
        self.assertEqual(store.events(),[])
        self.assertEqual(store.progress()['event_count'],0)

    def test_existing_junction_cannot_redirect_new_store_or_ancestor(self):
        target=self.root/'redirected-target';target.mkdir();link=self.root/'store-junction'
        if os.name=='nt':
            quoted=lambda p:str(p).replace("'","''")
            result=subprocess.run(['powershell','-NoProfile','-Command',
                f"New-Item -ItemType Junction -Path '{quoted(link)}' -Target '{quoted(target)}' | Out-Null"],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
        else:link.symlink_to(target,target_is_directory=True)
        catalog=self.api().Catalog(self.queue,fixture=True)
        for destination in [link,link/'events']:
            with self.assertRaisesRegex(ValueError,'redirect|junction|symbolic'):
                self.api().ReviewStore(catalog,destination)
        self.assertEqual(list(target.iterdir()),[])

    def test_malformed_UTC_and_commit_manifest_fail_with_controlled_errors(self):
        for value in ['2026-11-01Z','2026-11-01T11Z','2026-11-01X11:00:00Z']:
            with self.assertRaises(ValueError):self.api().utc(value)
        for i,value in enumerate([None,[],{'schema':'wur104_manual_commit_v1','batch_id':str(uuid4()),'events':[None]}]):
            store=self.store('corrupt-'+str(i));store.save(self.event(store))
            path=next(store.directory.glob('batch-*/commit.json'));path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):store.events()

    def test_empty_import_cannot_bypass_corrupt_history(self):
        store=self.store();store.save(self.event(store));export=store.export();export['events']=[]
        next(store.directory.glob('batch-*/event-*.json')).write_text('{bad')
        with self.assertRaises(ValueError):store.import_events(export)

    def test_concurrent_processes_save_distinct_targets_without_lock_read_race(self):
        store=self.store();events=[]
        for scope,case in [('BBOX','synthetic-gt-124'),('ANNOTATION','synthetic-gt-124'),('IMAGE','synthetic-gt-124'),
                           ('SCENE_MEMBERSHIP','synthetic-gt-124'),('IMAGE','synthetic-image-632'),('SCENE_MEMBERSHIP','synthetic-image-632')]:
            events.append(self.event(store,scope,case))
        start=self.root/'start'
        script="""import json,sys,time\nfrom pathlib import Path\nfrom harvest_ai.scripts.wur104_manual_store import Catalog,ReviewStore\ns=ReviewStore(Catalog(sys.argv[1],fixture=True),Path(sys.argv[2]))\nwhile not Path(sys.argv[3]).exists():time.sleep(.005)\ns.save(json.loads(Path(sys.argv[4]).read_text()))\n"""
        workers=[]
        for i,event in enumerate(events):
            path=self.root/f'worker-{i}.json';path.write_text(json.dumps(event))
            workers.append(subprocess.Popen([sys.executable,'-c',script,str(self.queue),str(store.directory),str(start),str(path)],
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=Path(__file__).resolve().parents[2]))
        import time
        time.sleep(.5);start.write_text('go')
        for worker in workers:
            stdout,stderr=worker.communicate(timeout=25);self.assertEqual(worker.returncode,0,stderr.decode(errors='replace'))
        self.assertEqual(len(store.events()),6)


if __name__=='__main__':unittest.main()
