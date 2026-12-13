import json,unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from fixtures import imported,annotated,confirmed
from uuid import uuid4
from PIL import Image
from harvest_ai.v2.validator import validate_bundle,load_json
from harvest_ai.v2.import_rgb import import_images
from harvest_ai.v2.store import SnapshotStore


class PilotTests(unittest.TestCase):
    def assert_valid(self,b,root):self.assertEqual(validate_bundle(b,root,allow_synthetic=True)['errors'],[])
    def test_exif_and_unknown_timestamp_not_inferred_from_mtime(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp,6);f=b['frames'][0]
            self.assertEqual((f['width'],f['height']),(20,40));self.assertEqual(f['raw']['exif_orientation'],6)
            self.assertIsNone(f['captured_utc']);self.assertIsNone(b['capture']['plant_id']);self.assertIsNone(f['camera_id'])
            self.assertEqual(b['protocol']['status'],'PROTOCOL_PENDING');self.assertEqual(b['observations'],[])
            self.assert_valid(b,root)

    def test_import_refuses_overwrite_and_synthetic_in_real_namespace(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);before=(root/'manifest.json').read_bytes()
            with self.assertRaises(ValueError):import_images(Path(tmp)/'SYNTHETIC-input',root,data_kind='SYNTHETIC_TEST')
            self.assertEqual((root/'manifest.json').read_bytes(),before)
            self.assertTrue(validate_bundle(b,root)['errors'])
            with self.assertRaises(ValueError):import_images(Path(tmp)/'SYNTHETIC-input',Path(tmp)/'outside-real-namespace')

    def test_valid_draft_and_all_missing_geometry_states(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);self.assert_valid(b,root)
            for visibility in ['fully_occluded','out_of_frame','unknown']:
                x=deepcopy(b);o=x['observations'][0];o.update(visibility=visibility,localization_status='unlocalized',evidence_basis=None,bbox_xyxy_px=None)
                self.assert_valid(x,root)

    def test_duplicates_references_bounds_and_invisible_geometry_rejected(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b)
            mutations=[lambda x:x['entities'].append(deepcopy(x['entities'][0])),
                lambda x:x['observations'][0].update(entity_id='missing'),
                lambda x:x['observations'][0].update(bbox_xyxy_px=[0,0,41,10]),
                lambda x:x['observations'][0].update(visibility='out_of_frame'),
                lambda x:x['evidence'][0]['source_hashes'].update({x['frames'][0]['frame_id']:'0'*64}),
                lambda x:x['review_events'][0]['target'].update(id='wrong'),
                lambda x:x['observations'][0].update(visible_segments=[[[0,0],[float('nan'),2]]])]
            for mutate in mutations:
                x=deepcopy(b);mutate(x)
                with self.subTest(mutation=mutate):self.assertTrue(validate_bundle(x,root,allow_synthetic=True)['errors'])

    def test_hash_path_and_manifest_digest_corruption_rejected(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp)
            for mutate in [lambda x:x['frames'][0]['rgb'].update(path='../escape.png'),
                lambda x:x['frames'][0]['rgb'].update(sha256='0'*64),
                lambda x:x.update(source_manifest_sha256='0'*64)]:
                x=deepcopy(b);mutate(x);self.assertTrue(validate_bundle(x,root,allow_synthetic=True)['errors'])
            p=root/b['frames'][0]['rgb']['path'];p.write_bytes(b'corrupt')
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_protocol_pending_blocks_verified_gt_coverage_and_cut_claims(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b)
            for mutate in [lambda x:x['associations'][0].update(status='verified',pedicel_id='P1'),
                lambda x:x['review_events'][0].update(verdict='GT_CORRECT'),
                lambda x:x.update(READY_FOR_CUT=True),lambda x:x['coverage'][0].update(status='complete'),
                lambda x:x['protocol'].update(status='EXTERNALLY_CONFIRMED')]:
                x=deepcopy(b);mutate(x);self.assertTrue(validate_bundle(x,root,allow_synthetic=True)['errors'])

    def test_landmark_null_contract_and_visible_geometry_bounds(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);o=b['observations'][0]
            k={'name':'fruit_attachment','presence':'present','visibility':'fully_occluded','localization_status':'unlocalized','xy_px':None,'xyz_m':None,'evidence_basis':None,'reason':'Hidden, no known point','evidence_ids':['E1']}
            o['landmarks']=[k];self.assert_valid(b,root)
            k['xy_px']=[1,1];self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])
            k.update(visibility='visible',localization_status='observed',xy_px=[40,0],evidence_basis='direct_rgb')
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_versioning_prefix_provenance_and_stale_save(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);store=SnapshotStore(root,allow_synthetic=True);first=store.current();draft=annotated(b)
            saved=store.save(draft,first['sha256']);self.assertTrue(Path(saved['path']).is_file());original=(root/'manifest.json').read_bytes()
            with self.assertRaisesRegex(ValueError,'stale'):store.save(draft,first['sha256'])
            current=store.current();tampered=deepcopy(draft);tampered['review_events'][0]['notes']='overwrite history'
            with self.assertRaises(ValueError):store.save(tampered,current['sha256'])
            no_event=deepcopy(draft);no_event['observations'][0]['ripeness']='ripe'
            with self.assertRaises(ValueError):store.save(no_event,current['sha256'])
            changed_frame=deepcopy(draft);changed_frame['frames'][0]['camera_id']='guessed-camera'
            with self.assertRaises(ValueError):store.save(changed_frame,current['sha256'])
            self.assertEqual((root/'manifest.json').read_bytes(),original)

    def test_concurrent_save_only_one_wins(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);store=SnapshotStore(root,allow_synthetic=True);base=store.current()['sha256'];b=annotated(b)
            def save():
                try:store.save(b,base);return 'saved'
                except ValueError:return 'blocked'
            with ThreadPoolExecutor(max_workers=2) as pool:self.assertEqual(sorted(pool.map(lambda _:save(),range(2))),['blocked','saved'])

    def test_strict_json_rejects_duplicate_keys_and_nonfinite(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.json'
            for text in ['{"a":1,"a":2}','{"a":NaN}']:
                p.write_text(text)
                with self.assertRaises(ValueError):load_json(p)

    def test_synthetic_import_cannot_write_into_protected_workspace_namespace(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp)
            with self.assertRaises(ValueError):import_images(Path(tmp)/'SYNTHETIC-input',Path('harvest_ai/models/SYNTHETIC-DO-NOT-CREATE'),data_kind='SYNTHETIC_TEST')

    def test_review_evidence_cannot_claim_observation_from_other_frame(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b)
            extra=deepcopy(b['frames'][0]);extra['frame_id']='frame-other';b['frames'].append(extra)
            b['evidence'][0]['frame_ids']=['frame-other'];b['evidence'][0]['source_hashes']={'frame-other':extra['rgb']['sha256']};b['evidence'][0]['observation_ids']=['O1']
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_external_protocol_cardinality_type_and_cut_gate(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=confirmed(annotated(b),root)
            b['evidence'][0]['observation_ids']=['O1','O2']
            a=b['associations'][0];a.update(status='verified',pedicel_id='P1')
            event=next(e for e in b['review_events'] if e['target']['collection']=='associations');event['verdict']='GT_CORRECT'
            self.assert_valid(b,root)
            duplicate=deepcopy(b);duplicate['associations'].append({**a,'association_id':'A2'})
            self.assertTrue(validate_bundle(duplicate,root,allow_synthetic=True)['errors'])
            wrong=deepcopy(b);wrong['entities'][1]['entity_type']='peduncle'
            self.assertTrue(validate_bundle(wrong,root,allow_synthetic=True)['errors'])
            c={'candidate_id':'C1','fruit_id':'F1','pedicel_id':'P1','association_id':'A1','frame_id':b['frames'][0]['frame_id'],
                'xy_px':[2,2],'xyz_m':None,'status':'PROPOSED_2D','geometry_basis':'SYNTHETIC manual2D only',
                'reviewer':'SYNTHETIC TEST ONLY','recorded_utc':'2026-10-31T01:00:00Z','evidence_ids':['E1'],
                'uncertainty_reason':'SYNTHETIC unknown physical3D','execution_authorized':False,'READY_FOR_CUT':False}
            b['cut_candidates']=[c];self.assert_valid(b,root)
            c['execution_authorized']=True;self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_latest_root_review_cannot_be_overridden_by_old_or_field_only_approval(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=confirmed(annotated(b),root);b['evidence'][0]['observation_ids']=['O1','O2']
            b['associations'][0].update(status='verified',pedicel_id='P1')
            e=next(e for e in b['review_events'] if e['target']['collection']=='associations');e['verdict']='GT_CORRECT';self.assert_valid(b,root)
            later=deepcopy(e);later.update(review_id=str(uuid4()),verdict='GT_INCORRECT',reviewed_utc='2026-10-31T02:00:00Z',supersedes_event_id=e['review_id']);b['review_events'].append(later)
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])
            b['review_events'].pop();e['target']['field_path']='/reason'
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_supersedes_requires_same_target_scope_and_prior_time(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);b['review_events'][1]['supersedes_event_id']=b['review_events'][0]['review_id']
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_landmark_evidence_must_bind_same_frame_and_observation(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);other=deepcopy(b['frames'][0]);other['frame_id']='other-frame';b['frames'].append(other)
            evidence=deepcopy(b['evidence'][0]);evidence.update(evidence_id='E2',frame_ids=['other-frame'],source_hashes={'other-frame':other['rgb']['sha256']},observation_ids=[]);b['evidence'].append(evidence)
            b['observations'][0]['landmarks']=[{'name':'fruit_attachment','presence':'present','visibility':'visible','localization_status':'observed','xy_px':[2,2],'xyz_m':None,'evidence_basis':'direct_rgb','reason':'SYNTHETIC','evidence_ids':['E2']}]
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_forged_exif_capture_timestamp_is_rejected(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b['frames'][0].update(captured_utc='2026-10-31T00:00:00Z',timestamp_status='EXIF_WITH_OFFSET')
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_reviewed_geometry_requires_rgb_evidence_for_exact_observation(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b)
            for mutate in [lambda x:x['evidence'][0].update(kind='protocol_document'),lambda x:x['evidence'][0].update(observation_ids=['O2'])]:
                x=deepcopy(b);mutate(x);self.assertTrue(validate_bundle(x,root,allow_synthetic=True)['errors'])

    def test_confirmed_absence_without_evidence_is_not_a_valid_negative(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);b['observations'][0].update(presence='absent_confirmed',visibility='unknown',localization_status='not_applicable',bbox_xyxy_px=None,evidence_basis=None,evidence_ids=[])
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_existing_observation_cannot_change_frame_or_physical_entity(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);store=SnapshotStore(root,allow_synthetic=True);b=annotated(b)
            b['associations']=[];b['review_events']=[e for e in b['review_events'] if e['target']['collection']!='associations']
            store.save(b,store.current()['sha256'])
            bad=deepcopy(b);bad['observations'][0].update(entity_id='P1',ripeness=None,morphology=None)
            new=deepcopy(bad['review_events'][0]);new.update(review_id=str(uuid4()),reviewed_utc='2026-10-31T02:00:00Z');bad['review_events'].append(new)
            with self.assertRaisesRegex(ValueError,'identity'):store.save(bad,store.current()['sha256'])

    def test_all_eight_exif_transforms_map_raw_pixel_centers_correctly(self):
        with TemporaryDirectory() as tmp:
            for code in range(1,9):
                source=Path(tmp)/f'SYNTHETIC-source{code}';source.mkdir();image=Image.new('RGB',(4,3))
                for y in range(3):
                    for x in range(4):image.putpixel((x,y),(x*50,y*70,20+x+y))
                exif=Image.Exif();exif[274]=code;image.save(source/'SYNTHETIC.png',exif=exif)
                output=Path(tmp)/f'SYNTHETIC-bundle{code}';import_images(source,output,data_kind='SYNTHETIC_TEST');bundle=load_json(output/'manifest.json');frame=bundle['frames'][0];matrix=frame['raw_to_oriented']
                with Image.open(output/frame['rgb']['path']) as oriented:
                    for y in range(3):
                        for x in range(4):
                            u=matrix[0][0]*x+matrix[0][1]*y+matrix[0][2];v=matrix[1][0]*x+matrix[1][1]*y+matrix[1][2]
                            self.assertEqual(oriented.getpixel((u,v)),image.getpixel((x,y)))

    def test_explicit_exif_timezone_and_camera_metadata_are_preserved(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'SYNTHETIC-source';source.mkdir();image=Image.new('RGB',(5,3));exif=Image.Exif();exif[36867]='2026:10:31 10:20:30';exif[36881]='+07:00';exif[271]='SYNTHETIC MAKE';exif[272]='SYNTHETIC MODEL';image.save(source/'SYNTHETIC.png',exif=exif)
            output=Path(tmp)/'SYNTHETIC-bundle';import_images(source,output,data_kind='SYNTHETIC_TEST');b=load_json(output/'manifest.json');f=b['frames'][0]
            self.assertEqual(f['captured_utc'],'2026-10-31T03:20:30+00:00');self.assertEqual(f['camera_model'],'SYNTHETIC MODEL');self.assertIsNone(f['camera_id']);self.assert_valid(b,output)

    def test_snapshot_parent_chain_corruption_is_explicit_failure(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);store=SnapshotStore(root,allow_synthetic=True);saved=store.save(annotated(b),store.current()['sha256']);path=Path(saved['path']);record=load_json(path);record['parent_sha256']='0'*64;path.write_text(json.dumps(record),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'chain'):store.current()

    def test_pending_landmark_absence_without_review_is_rejected(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);b['observations'][0]['landmarks']=[{'name':'fruit_attachment','presence':'absent_confirmed','visibility':'unknown','localization_status':'not_applicable','xy_px':None,'xyz_m':None,'evidence_basis':None,'reason':'SYNTHETIC unsupported absence','evidence_ids':[]}]
            self.assertTrue(validate_bundle(b,root,allow_synthetic=True)['errors'])

    def test_exif_modification_datetime_is_not_claimed_as_capture_time(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'SYNTHETIC-source';source.mkdir();image=Image.new('RGB',(5,3));exif=Image.Exif();exif[306]='2026:10:31 10:20:30';exif[36881]='+07:00';image.save(source/'SYNTHETIC.png',exif=exif)
            output=Path(tmp)/'SYNTHETIC-bundle';import_images(source,output,data_kind='SYNTHETIC_TEST');b=load_json(output/'manifest.json');f=b['frames'][0]
            self.assertIsNone(f['captured_utc']);self.assertEqual(f['timestamp_status'],'UNKNOWN');self.assertEqual(f['timestamp_raw'],'2026:10:31 10:20:30')
            self.assertIn('DateTimeOriginal',f['timestamp_reason']);self.assert_valid(b,output)

    def test_association_revision_keeps_prior_evidence_and_review_history_valid(self):
        with TemporaryDirectory() as tmp:
            b,root=imported(tmp);b=annotated(b);store=SnapshotStore(root,allow_synthetic=True);store.save(b,store.current()['sha256']);old=json.dumps(b['review_events'])
            evidence=deepcopy(b['evidence'][0]);evidence.update(evidence_id='E2',notes='SYNTHETIC second inspection',recorded_utc='2026-10-31T02:00:00Z');b['evidence'].append(evidence)
            b['associations'][0].update(status='unknown',evidence_ids=['E2'])
            event=deepcopy(next(e for e in b['review_events'] if e['target']['collection']=='associations'));event.update(review_id=str(uuid4()),verdict='UNKNOWN',reviewed_utc='2026-10-31T02:00:00Z',evidence_ids=['E2']);b['review_events'].append(event)
            self.assert_valid(b,root);store.save(b,store.current()['sha256']);self.assertEqual(json.dumps(b['review_events'][:-1]),old)


if __name__=='__main__':unittest.main()
