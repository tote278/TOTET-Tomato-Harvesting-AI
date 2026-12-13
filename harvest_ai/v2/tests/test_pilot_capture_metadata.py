"""Metadata QA only. Test pixels, when needed, live in marked temporary fixtures."""
import copy,hashlib,importlib,json,tempfile,unittest
from pathlib import Path
from PIL import Image
from unittest.mock import patch


class PilotMetadataTests(unittest.TestCase):
    def api(self):return importlib.import_module('harvest_ai.v2.pilot_capture_metadata')

    def test_28_row_template_is_a_plan_not_a_real_capture_bundle(self):
        a=self.api();plan=a.capture_plan_template();result=a.validate_capture_plan(plan)
        self.assertTrue(result['valid']);self.assertEqual(result['captured_verified'],0)
        self.assertEqual(len(plan['captures']),28);self.assertTrue(plan['plan_only'])
        self.assertEqual(plan['data_kind'],'CAPTURE_PLAN_NOT_DATASET');self.assertNotIn('namespace',plan)
        self.assertFalse(result['READY_FOR_CUT']);self.assertFalse(result['dataset_ready_for_training'])

    def test_require_captured_blocks_all_empty_slots(self):
        result=self.api().validate_capture_plan(self.api().capture_plan_template(),require_captured=True)
        self.assertFalse(result['valid']);self.assertEqual(result['captured_verified'],0)
        self.assertIn('MISSING_REAL_CAPTURES',' '.join(result['errors']))

    def test_same_fruit_or_plant_views_cannot_cross_splits(self):
        a=self.api();plan=a.capture_plan_template();plan['captures'][0]['dataset_split']='train'
        plan['captures'][1]['dataset_split']='test'
        result=a.validate_capture_plan(plan)
        self.assertFalse(result['valid']);self.assertIn('SPLIT_GROUP',' '.join(result['errors']))

    def test_duplicate_ids_wrong_counts_or_claimed_approval_rejected(self):
        a=self.api()
        for mutation in [lambda p:p['captures'].append(copy.deepcopy(p['captures'][0])),
                         lambda p:p['captures'][1].update(frame_id=p['captures'][0]['frame_id']),
                         lambda p:p.update(READY_FOR_CUT=True),lambda p:p.update(plan_only=False)]:
            plan=a.capture_plan_template();mutation(plan);self.assertFalse(a.validate_capture_plan(plan)['valid'])

    def test_malformed_types_are_rejected_without_crashing(self):
        a=self.api()
        for field in ('capture_role','dataset_split','capture_status'):
            plan=a.capture_plan_template();plan['captures'][0][field]=[]
            self.assertFalse(a.validate_capture_plan(plan)['valid'])
        for field in ('plan_id','description'):
            plan=a.capture_plan_template();plan[field]=None
            self.assertFalse(a.validate_capture_plan(plan)['valid'])

    def test_planned_timestamp_reason_must_be_nonempty_text(self):
        a=self.api()
        for reason in ([],None,''):
            plan=a.capture_plan_template();plan['captures'][0]['timestamp_reason']=reason
            self.assertFalse(a.validate_capture_plan(plan)['valid'])

    def test_three_fruits_and_two_contexts_are_required_per_plant(self):
        a=self.api();plan=a.capture_plan_template()
        for row in plan['captures']:
            if row['fruit_id']=='P001-F03':
                row['plant_id']='P002';row['split_group_id']='GROUP-P002'
        self.assertFalse(a.validate_capture_plan(plan)['valid'])

    def test_shared_split_group_cannot_cross_dataset_splits(self):
        a=self.api();plan=a.capture_plan_template()
        for row in plan['captures']:
            row['split_group_id']='SAME-GROUP'
            row['dataset_split']='train' if row['plant_id']=='P001' else 'test'
        self.assertFalse(a.validate_capture_plan(plan)['valid'])

    def captured_fixture(self,root):
        a=self.api();plan=a.capture_plan_template();p=root/'SYNTHETIC-raw.jpg'
        image=Image.new('RGB',(8,4),(30,80,120));exif=Image.Exif();exif[274]=6;image.save(p,exif=exif)
        row=plan['captures'][0];row.update(capture_status='CAPTURED',image_path=p.name,
            source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),oriented_width=4,oriented_height=8,
            timestamp_reason='SYNTHETIC TEST ONLY: source has no capture timezone; remains UNKNOWN')
        return plan,p

    def test_real_file_metadata_checks_hash_and_EXIF_without_writing_bundle(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC-METADATA-') as temp:
            root=Path(temp);plan,p=self.captured_fixture(root);before=p.read_bytes()
            result=self.api().validate_capture_plan(plan,images_root=root)
            self.assertTrue(result['valid'],result['errors']);self.assertEqual(result['captured_verified'],1)
            self.assertEqual(p.read_bytes(),before);self.assertEqual(list(root.iterdir()),[p])
            plan['captures'][0]['oriented_width']=8;self.assertFalse(self.api().validate_capture_plan(plan,images_root=root)['valid'])
            plan['captures'][0]['oriented_width']=4;plan['captures'][0]['source_sha256']='0'*64
            self.assertFalse(self.api().validate_capture_plan(plan,images_root=root)['valid'])

    def test_plan_cannot_sneak_source_files_path_traversal_or_false_timestamp(self):
        a=self.api()
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC-METADATA-') as temp:
            root=Path(temp);plan,p=self.captured_fixture(root)
            for name,value in [('image_path','../outside.jpg'),('image_path','C:/outside.jpg'),('captured_utc','2026-11-02')]:
                bad=copy.deepcopy(plan);bad['captures'][0][name]=value
                self.assertFalse(a.validate_capture_plan(bad,images_root=root)['valid'])

    def test_template_creation_is_exclusive_and_forbidden_in_real_pilot(self):
        a=self.api()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'plan.json';a.write_template(p);before=p.read_bytes()
            with self.assertRaises(FileExistsError):a.write_template(p)
            self.assertEqual(p.read_bytes(),before)
        with self.assertRaises(ValueError):a.write_template(a.V2/'pilot/real/DO-NOT-CREATE.json')

    def test_template_rejects_windows_ADS_and_traversal(self):
        a=self.api()
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC-OUTPUT-') as temp:
            root=Path(temp);blocked=root/'laboro_little';blocked.mkdir()
            with patch.object(a,'V2',root/'harvest_ai/v2'):
                with self.assertRaises(ValueError):a.write_template(Path(str(blocked)+':SYNTHETIC-PLAN.json'))
                with self.assertRaises(ValueError):a.write_template(root/'sub/../SYNTHETIC-plan.json')
                with self.assertRaises(ValueError):a.write_template(root/'NUL.json')


if __name__=='__main__':unittest.main()
