"""Synthetic receipt-only reporting regression. No HEF parsing, model/device or dataset calls."""
import hashlib,json,os,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]/'reports'

class ResumeReportTests(unittest.TestCase):
    def fixture(self,temp,all_tasks=False,protected='PASS'):
        work=Path(temp);scripts=work/'harvest_ai/reports';scripts.mkdir(parents=True)
        for source in SOURCE.glob('*wur_hailo_resume*.py'):shutil.copyfile(source,scripts/source.name)
        run=work/'harvest_ai/exports/wur_hailo8l/SYNTHETIC_TEST';run.mkdir(parents=True)
        report=scripts/'evidence';report.mkdir()
        def write(p,d):p.write_text(json.dumps(d))
        write(scripts/'wur_hailo8l_active_audit.json',{'run_id':'SYNTHETIC_TEST','source_run_id':'SYNTHETIC_TEST_OLD',
            'report':str(report),'artifacts':str(run)})
        write(report/'wsl_preflight.json',{'status':'PASS'})
        write(report/'protected_integrity.json',{'status':protected,'protected_files':1,'unchanged':1 if protected=='PASS' else 0})
        if all_tasks:
            for task in ('detect','peduncle_pose','petiole_pose'):
                folder=run/task;(folder/'best_hailo_model').mkdir(parents=True)
                (folder/'best_hailo_model/best.hef').write_bytes(b'SYNTHETIC_TEST_NOT_REAL_HEF')
                write(folder/'export_status.json',{'PT_VERIFIED':True,'ONNX_EXPORTED':True,'HEF_COMPILED':True,
                      'status':'COMPILED_RUNTIME_UNVERIFIED'})
                write(folder/'hef_inspection.json',{'shape_validation':'PASS','internal_xxhash_valid':True,
                      'header':{'hw_arch':'PROTO__HW_ARCH__HAILO8L'},
                      'sha256':hashlib.sha256(b'SYNTHETIC_TEST_NOT_REAL_HEF').hexdigest()})
                write(folder/'model_provenance.json',{'sha256':'SYNTHETIC_TEST_PT'})
                write(folder/'prepared_inputs.json',{'files':{'model_provenance.json':hashlib.sha256((folder/'model_provenance.json').read_bytes()).hexdigest()}})
                status=json.loads((folder/'export_status.json').read_text())
                status['artifact_sha256']={rel:hashlib.sha256((folder/rel).read_bytes()).hexdigest()
                    for rel in ('best_hailo_model/best.hef','hef_inspection.json')}
                write(folder/'export_status.json',status)
            origin=work/'SYNTHETIC_TEST_OLD/detect';origin.parent.mkdir()
            shutil.copytree(run/'detect',origin)
            files={p.relative_to(origin).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in origin.rglob('*') if p.is_file()}
            write(run/'detect/reuse_provenance.json',{'source_directory':str(origin),'files':files,
                'source_status_sha256':files['export_status.json'],'source_inspection_sha256':files['hef_inspection.json'],
                'hef_sha256':files['best_hailo_model/best.hef']})
        return work,run,report,scripts/'finalize_wur_hailo_resume.py'

    def generate(self,script,report):
        env=dict(os.environ,PYTHONPATH=str(SOURCE.parent/'scripts'))
        result=subprocess.run([sys.executable,str(script)],capture_output=True,text=True,env=env)
        self.assertEqual(result.returncode,0,result.stderr)
        return json.loads((report/'final_receipt.json').read_text()),(script.parent/'WUR_HAILO8L_EXPORT_STAGING.md').read_text(encoding='utf-8')

    def test_missing_detect_cannot_be_labelled_reused_pass(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_TEST_report_') as temp:
            _,_,report,script=self.fixture(temp)
            receipt,_=self.generate(script,report)
            self.assertFalse(receipt['models']['detect']['HEF_COMPILED'].startswith('PASS'))

    def test_complete_synthetic_receipt_chain_can_pass_compiler_reporting_only(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_TEST_report_') as temp:
            _,_,report,script=self.fixture(temp,all_tasks=True)
            receipt,_=self.generate(script,report)
            self.assertEqual(receipt['status'],'COMPILED_DFC_VERIFIED_PI_BLOCKED_DNS')
            self.assertEqual(receipt['models']['detect']['HEF_COMPILED'],'PASS_REUSED')
            self.assertEqual(receipt['models']['peduncle_pose']['PI_INFERENCE'],'UNKNOWN_NOT_RUN')

    def test_tampered_hef_cannot_be_promoted_by_stale_flags(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_TEST_report_') as temp:
            _,run,report,script=self.fixture(temp,all_tasks=True)
            (run/'peduncle_pose/best_hailo_model/best.hef').write_bytes(b'SYNTHETIC_TAMPER')
            receipt,_=self.generate(script,report)
            self.assertNotEqual(receipt['status'],'COMPILED_DFC_VERIFIED_PI_BLOCKED_DNS')
            self.assertNotEqual(receipt['models']['peduncle_pose']['TENSOR_INSPECTION'],'PASS_DFC_ONLY')

    def test_integrity_failure_blocks_overall_verified_claim(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_TEST_report_') as temp:
            _,_,report,script=self.fixture(temp,all_tasks=True,protected='FAIL')
            receipt,_=self.generate(script,report)
            self.assertNotEqual(receipt['status'],'COMPILED_DFC_VERIFIED_PI_BLOCKED_DNS')

    def test_absent_loader_and_tests_are_explicit_unknown_not_asserted(self):
        with tempfile.TemporaryDirectory(prefix='SYNTHETIC_TEST_report_') as temp:
            _,_,report,script=self.fixture(temp)
            receipt,document=self.generate(script,report)
            self.assertEqual(receipt['models']['petiole_pose'].get('ACTUAL_TRAIN_LOADER'),'NOT_RUN')
            self.assertEqual(receipt.get('test_verification',{}).get('status'),'UNKNOWN_NOT_RECORDED')
            self.assertNotIn('actual prepared task loaders also check320TRAIN',document)
            self.assertNotIn('module_tests.log` (138tests)',document)

if __name__=='__main__':unittest.main()
