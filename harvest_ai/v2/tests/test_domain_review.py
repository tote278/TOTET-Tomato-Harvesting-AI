import base64
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
import concurrent.futures
from uuid import uuid4
from unittest.mock import patch
try:
    from .domain_fixtures import manifest,event
except ImportError:
    from domain_fixtures import manifest,event


class DomainReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='SYNTHETIC-DOMAIN-');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.path=manifest(self.root)

    def api(self):return importlib.import_module('harvest_ai.v2.domain_review')

    def store(self,name='review'):
        a=self.api();return a.DomainStore(a.DomainCatalog(self.path,fixture=True),self.root/name)

    def test_default_pending_and_blank_decision_cannot_be_saved(self):
        store=self.store();self.assertEqual(store.progress()['case_status'],{'SYN-001':'PENDING_REVIEW','SYN-002':'PENDING_REVIEW','SYN-003':'PENDING_REVIEW'})
        for value in ('',None,'ELONGATED_CANDIDATE_FROM_AI'):
            e=event(store);e['decision']['morphology']=value
            with self.assertRaises(ValueError):store.save(e)
        self.assertEqual(store.events(),[])

    def test_manual_identity_and_attestation_are_required(self):
        store=self.store()
        for change in (dict(reviewer=''),dict(manual_inspection=False),dict(review_status='APPROVED'),dict(training_authorized=True)):
            with self.assertRaises(ValueError):store.save(event(store,**change))

    def test_save_load_restart_keeps_source_bytes_and_immutable_events(self):
        store=self.store();before={p:p.read_bytes() for p in (self.root/'images').iterdir()};manifest_before=self.path.read_bytes();e=event(store);store.save(e)
        self.assertEqual(self.store().events(),[e]);self.assertEqual(before,{p:p.read_bytes() for p in before})
        self.assertEqual(self.path.read_bytes(),manifest_before)

    def test_fruit_observation_does_not_review_whole_image_or_other_cases(self):
        store=self.store();store.save(event(store));p=store.progress()
        self.assertEqual(p['case_status']['SYN-001'],'PARTIALLY_REVIEWED');self.assertEqual(p['image_overviews_reviewed'],0)
        self.assertEqual(p['case_status']['SYN-002'],'PENDING_REVIEW');self.assertEqual(p['reference_targets'],0)

    def test_elongated_or_size_yes_needs_specific_fruit_ROI_and_real_artifact(self):
        store=self.store();e=event(store,scope='IMAGE_OVERVIEW');e['decision']['morphology']='ELONGATED_CANDIDATE'
        with self.assertRaises(ValueError):store.save(e)
        e=event(store);e['decision']['size_confirmation']='YES'
        with self.assertRaises(ValueError):store.save(e)
        e['decision']['size_evidence']={'artifact_sha256':'0'*64,'kind':'SOURCE_DOCUMENT','target_link':'SYNTHETIC target explanation'}
        with self.assertRaises(ValueError):store.save(e)

    def test_uploaded_evidence_is_hashed_and_referenced_not_asserted_as_physical_truth(self):
        store=self.store();payload=b'SYNTHETIC size evidence document; NOT REAL'
        saved=store.add_evidence('SYNTHETIC.txt',base64.b64encode(payload).decode())
        e=event(store);e['decision'].update(morphology='ELONGATED_CANDIDATE',size_confirmation='YES',reference_assessment='YES',research_interest='YES',
            size_evidence={'artifact_sha256':saved['sha256'],'kind':'SOURCE_DOCUMENT','target_link':'SYNTHETIC source explicitly concerns this fixture fruit'})
        store.save(e);p=store.progress();self.assertEqual(p['elongated_targets_with_evidence'],1);self.assertEqual(p['size_yes_targets_with_artifact'],1)
        self.assertEqual(p['reference_targets'],1);self.assertFalse(p['training_authorized']);self.assertEqual(store.evidence(saved['sha256'])['data_base64'],base64.b64encode(payload).decode())

    def test_bbox_path_SHA_source_binding_and_unknown_fields_rejected(self):
        store=self.store()
        for mutation in (lambda e:e.update(case_sha256='0'*64),lambda e:e['binding'].update(source_sha256='0'*64),
                         lambda e:e['target'].update(roi_xyxy_px=[-1,0,30,40]),lambda e:e.update(extra='not allowed'),
                         lambda e:e.update(event_id='../source')):
            e=event(store);mutation(e)
            with self.assertRaises(ValueError):store.save(e)
        self.assertEqual(store.events(),[])

    def test_changed_raw_or_manifest_fails_before_save_and_image_reads(self):
        store=self.store();e=event(store);(self.root/'images/SYNTHETIC-1.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):store.save(e)
        with self.assertRaises(ValueError):store.catalog.image('SYN-001')

    def test_revision_duplicate_conflict_and_fork_protection(self):
        store=self.store();e=event(store);store.save(e)
        with self.assertRaises(ValueError):store.save(e)
        revision=copy.deepcopy(e);revision.update(event_id=str(uuid4()),supersedes=e['event_id'],notes='SYNTHETIC correction')
        revision['decision']['morphology']='ROUND_OR_OTHER';store.save(revision)
        with self.assertRaises(ValueError):store.save(event(store))
        fork=copy.deepcopy(revision);fork['event_id']=str(uuid4())
        with self.assertRaises(ValueError):store.save(fork)
        self.assertEqual(len(self.store().events()),2);self.assertEqual(store.progress()['morphology_heads']['ROUND_OR_OTHER'],1)

    def test_export_import_roundtrip_and_conflict_atomic(self):
        a=self.store('a');first=event(a);a.save(first);value=a.export();b=self.store('b');b.import_events(value);b.import_events(value)
        self.assertEqual(b.events(),[first]);bad=copy.deepcopy(value);bad['events'].append(event(b,case='SYN-002'));bad['events'][0]['notes']='conflict'
        with self.assertRaises(ValueError):b.import_events(bad)
        self.assertEqual(b.events(),[first]);self.assertIn('case_id',b.csv_export());self.assertIn('SYN-001',b.csv_export())

    def test_corruption_missing_size_evidence_and_traversal_fail_closed(self):
        store=self.store();store.save(event(store));path=next(store.directory.glob('batch-*/event-*.json'));path.write_text('{broken',encoding='utf-8')
        with self.assertRaises(ValueError):self.store().events()
        for bad in ('../source','C:stream','x'*64):
            with self.assertRaises(ValueError):self.store('other').evidence(bad)

    def test_historical_holdout_never_qualifies_for_derivative_shortlist(self):
        store=self.store();saved=store.add_evidence('SYNTHETIC.txt',base64.b64encode(b'SYNTHETIC ONLY').decode())
        e=event(store,case='SYN-003');e['decision'].update(morphology='ELONGATED_CANDIDATE',size_confirmation='YES',reference_assessment='YES',research_interest='YES',
            size_evidence={'artifact_sha256':saved['sha256'],'kind':'MEASURED_REFERENCE','target_link':'SYNTHETIC explanation, not real scale'})
        store.save(e);p=store.progress();self.assertEqual(p['reference_targets'],1);self.assertEqual(p['derivative_research_shortlist_targets'],0)
        self.assertIn('HISTORICAL_HOLDOUT',store.catalog.context('SYN-003')['research_blockers'])

    def test_different_archive_same_group_does_not_count_as_independent_multiview(self):
        store=self.store();store.save(event(store));store.save(event(store,case='SYN-002'))
        p=store.progress();self.assertEqual(p['cases_seen'],2);self.assertIsNone(p['independent_fruits_verified']);self.assertFalse(p['multiview_verified'])

    def test_fixture_paths_and_synthetic_export_cannot_enter_real_store(self):
        a=self.api()
        with self.assertRaises(ValueError):a.DomainStore(a.DomainCatalog(self.path,fixture=True),a.REVIEW_ROOT)
        with self.assertRaises(ValueError):a.DomainCatalog(self.path,fixture=False)

    def test_description_correction_keeps_same_target_and_cannot_duplicate_ROI(self):
        store=self.store();e=event(store);store.save(e);revision=copy.deepcopy(e)
        revision.update(event_id=str(uuid4()),supersedes=e['event_id'])
        revision['target']=self.api().make_target('FRUIT',[10,10,40,60],'SYNTHETIC corrected description',e['binding']['source_sha256'])
        store.save(revision);self.assertEqual(store.progress()['active_target_observations'],1)
        duplicate=copy.deepcopy(revision);duplicate.update(event_id=str(uuid4()),supersedes=None)
        with self.assertRaises(ValueError):store.save(duplicate)

    def test_needs_recheck_overview_is_seen_but_not_counted_reviewed(self):
        store=self.store();store.save(event(store,scope='IMAGE_OVERVIEW',review_status='NEEDS_RECHECK'))
        p=store.progress();self.assertEqual(p['cases_seen'],1);self.assertEqual(p['image_overviews_reviewed'],0)

    def test_full_frame_and_missing_single_fruit_attestation_rejected(self):
        store=self.store();e=event(store);e['single_fruit_confirmed']=False
        with self.assertRaises(ValueError):store.save(e)
        e=event(store);e['target']=self.api().make_target('FRUIT',[0,0,120,80],'SYNTHETIC whole frame',e['binding']['source_sha256'])
        with self.assertRaises(ValueError):store.save(e)

    def test_export_portable_between_identical_temp_catalog_locations(self):
        first=self.store();first.save(event(first));value=first.export()
        newroot=self.root/'other';path=manifest(newroot)
        a=self.api();other=a.DomainStore(a.DomainCatalog(path,fixture=True),newroot/'review')
        other.import_events(value);self.assertEqual(other.events(),first.events())

    def test_corrupt_artifact_shape_and_import_types_raise_validation_errors(self):
        store=self.store();saved=store.add_evidence('SYNTHETIC.txt',base64.b64encode(b'SYNTHETIC').decode())
        path=store.root/'evidence'/(saved['sha256']+'.json');path.write_text('[]',encoding='utf-8')
        with self.assertRaises(ValueError):store.evidence(saved['sha256'])
        value=self.store('new').export();value['artifacts']=[dict(schema='totet.v2.domain_evidence_artifact_v1',sha256='0'*64,filename='SYNTHETIC',data_base64=None,synthetic_fixture=True)]
        with self.assertRaises(ValueError):self.store('new').import_events(value)

    def test_group_holdout_propagates_across_archives_without_raw_hash_equality(self):
        value=json.loads(self.path.read_text())
        for n,case in enumerate(value['cases'][:2],1):
            folder=self.root/f'archive{n}';folder.mkdir();path=folder/'img (128).png'
            path.write_bytes((self.root/case['source_path']).read_bytes())
            case.update(source_id=f'mendeley_dataset{n}',source_path=f'archive{n}/img (128).png',source_split='train' if n==1 else 'val')
        self.path.write_text(json.dumps(value),encoding='utf-8');store=self.store()
        self.assertIn('GROUP_HOLDOUT',store.catalog.context('SYN-001')['research_blockers'])
        saved=store.add_evidence('SYNTHETIC.txt',base64.b64encode(b'SYNTHETIC ONLY').decode())
        e=event(store);e['decision'].update(morphology='ELONGATED_CANDIDATE',size_confirmation='YES',reference_assessment='YES',research_interest='YES',
            size_evidence={'artifact_sha256':saved['sha256'],'kind':'SOURCE_DOCUMENT','target_link':'SYNTHETIC target only'})
        store.save(e);self.assertEqual(store.progress()['derivative_research_shortlist_targets'],0)
        store.save(event(store,case='SYN-002'))
        self.assertEqual(store.progress()['distinct_proxy_groups_seen'],1)

    def test_invalid_unicode_does_not_poison_evidence_digest(self):
        store=self.store();text=base64.b64encode(b'SYNTHETIC bytes').decode()
        with self.assertRaises(ValueError):store.add_evidence('SYNTHETIC-\ud800.txt',text)
        saved=store.add_evidence('SYNTHETIC-valid.txt',text)
        self.assertEqual(store.evidence(saved['sha256'])['filename'],'SYNTHETIC-valid.txt')

    def test_interrupted_evidence_publication_leaves_no_final_partial_artifact(self):
        store=self.store();text=base64.b64encode(b'SYNTHETIC interrupted upload').decode()
        with patch('harvest_ai.v2.domain_review.os.fsync',side_effect=OSError('SYNTHETIC fsync interruption')):
            with self.assertRaises(OSError):store.add_evidence('SYNTHETIC.txt',text)
        self.assertEqual(list((store.root/'evidence').glob('[0-9a-f]'*64+'.json')),[])
        saved=store.add_evidence('SYNTHETIC.txt',text);self.assertEqual(store.evidence(saved['sha256'])['filename'],'SYNTHETIC.txt')

    def test_numeric_ROI_representations_cannot_duplicate_active_target(self):
        store=self.store();e=event(store);store.save(e)
        duplicate=event(store);duplicate['target']=self.api().make_target('FRUIT',[10.,10.,40.,60.],'SYNTHETIC same ROI floats',e['binding']['source_sha256'])
        with self.assertRaises(ValueError):store.save(duplicate)
        a=self.api().make_target('FRUIT',[-0.,1.,2.,3.],'SYNTHETIC',e['binding']['source_sha256'])
        b=self.api().make_target('FRUIT',[0,1,2,3],'SYNTHETIC',e['binding']['source_sha256'])
        self.assertEqual(a['target_id'],b['target_id'])

    def test_concurrent_same_target_saves_publish_one_head(self):
        a,b=self.store(),self.store();events=[event(a),event(b)]
        def save(pair):
            store,e=pair
            try:store.save(e);return 'SAVED'
            except ValueError:return 'CONFLICT'
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(save,[(a,events[0]),(b,events[1])]))
        self.assertCountEqual(results,['SAVED','CONFLICT']);self.assertEqual(len(a.events()),1)

    def test_CSV_contains_target_attestation_and_escapes_formula_cells(self):
        store=self.store();e=event(store,reviewer='=SYNTHETIC_FORMULA');store.save(e)
        text=store.csv_export();self.assertIn('target_description',text);self.assertIn('single_fruit_confirmed',text)
        self.assertIn("'=SYNTHETIC_FORMULA",text)


if __name__=='__main__':unittest.main()
