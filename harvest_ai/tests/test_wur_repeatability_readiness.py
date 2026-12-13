"""Bounded research controls; no SDK/device/model calls."""
import unittest
from harvest_ai.pi_staging.wur.repeatability import validate_sequence,compare_raw,validate_bindings,durable_attempt
from harvest_ai.pi_staging.wur.validation104 import partition_members,require_unique_jobs,execution_jobs
import numpy as np

def raw(rows):return [[np.array(rows,np.float32).reshape(-1,5),*[np.empty((0,5),np.float64) for _ in range(3)]]]

class RepeatabilityReadinessTests(unittest.TestCase):
    def test_frozen_order_and_two_per_arm_only(self):
        seq=[('A1',.5),('B1',.3),('A2',.5),('B2',.3)]
        validate_sequence(seq)
        for bad in (seq+[('A3',.5)],list(reversed(seq)),[('A1',.5)]*4):
            with self.assertRaises(ValueError):validate_sequence(bad)

    def test_row_order_is_separate_from_numeric_change(self):
        a=raw([[.1,.1,.2,.2,.9],[.5,.5,.6,.6,.9]])
        b=raw([[.5,.5,.6,.6,.9],[.1,.1,.2,.2,.9]])
        result=compare_raw(a,b)
        self.assertTrue(result['unordered_numeric_equal']);self.assertFalse(result['ordered_equal'])

    def test_numeric_drift_fails_fixed_tolerance_even_with_equal_score(self):
        a=raw([[.1,.1,.3,.3,.9]]);b=raw([[.10001,.1,.3,.3,.9]])
        result=compare_raw(a,b)
        self.assertFalse(result['unordered_numeric_equal']);self.assertEqual(result['tolerance'],1e-6)
        self.assertGreater(result['pairs'][0]['iou'],.99)

    def test_class_changes_cannot_match_same_box(self):
        a=raw([[.1,.1,.3,.3,.9]]);b=raw([]);b[0][1]=a[0][0]
        result=compare_raw(a,b)
        self.assertFalse(result['unordered_numeric_equal']);self.assertEqual(len(result['pairs']),0)

    def test104_partition_is_exact_and_disjoint(self):
        members=[{'image_id':i,'split':'val'} for i in range(104)]
        result=partition_members(members,[1,2,3,4,5,6],[1,2,3,4,5,6])
        self.assertEqual(len(result['A_remaining']),98);self.assertEqual(len(result['B_remaining']),98)
        for a,b in [([1]*6,[1,2,3,4,5,6]),([1,2,3,4,5,999],[1,2,3,4,5,6])]:
            with self.assertRaises(ValueError):partition_members(members,a,b)

    def test_duplicate_jobs_fail_before_execution(self):
        require_unique_jobs([('A',1),('B',1)],set())
        with self.assertRaises(ValueError):require_unique_jobs([('A',1),('A',1)],set())
        with self.assertRaises(ValueError):require_unique_jobs([('A',1)],{('A',1)})

    def test_future_job_list_has196_and_no_reused_inference(self):
        reused=[123,201,281,316,632,691]
        members=[{'image_id':i,'split':'val'} for i in [*range(1,99),*reused]]
        partition=partition_members(members,reused,reused)
        jobs=execution_jobs(partition)
        self.assertEqual(len(jobs),196);self.assertEqual(len(set(jobs)),196)
        self.assertFalse(any(image in reused for arm,image in jobs))
        with self.assertRaises(ValueError):execution_jobs(dict(partition,A_remaining=[1]*98))

    def test_selected_model_input_and_imports_must_be_bound(self):
        inp='reports/old/detect/input_2.npy';hef='detect/best_hailo_model/best.hef'
        plan={'img_id':281,'input_file':inp,'input_sha256':'115dbedee4eff49364391d4b48e12020b87d397ec30daec3ca5874fe115260de',
            'hef_file':hef,'hef_sha256':'6cd7f43b1f4d521cde996ee8c1292a7031d157dc874059419c995a60b43ffd35',
            'helper_release':'code/helper','native_release':'code/native','bindings':{}}
        plan['bindings']={inp:plan['input_sha256'],hef:plan['hef_sha256'],'code/helper/nms_override.py':'a'*64,'code/native/wur/runner.py':'b'*64}
        validate_bindings(plan)
        for bad in (dict(plan,input_file='reports/old/detect/input_1.npy'),dict(plan,input_sha256='c'*64),
                    dict(plan,bindings={k:v for k,v in plan['bindings'].items() if 'runner.py' not in k})):
            with self.assertRaises(ValueError):validate_bindings(bad)

    def test_durable_attempt_survives_interrupt_and_refuses_duplicate(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            path=Path(folder)/'A1-attempt.json'
            durable_attempt(path,{'label':'A1','input_sha256':'a'*64})
            try:raise KeyboardInterrupt()
            except KeyboardInterrupt:pass
            self.assertEqual(json.loads(path.read_text())['status'],'INFERENCE_ATTEMPTED')
            with self.assertRaises(FileExistsError):durable_attempt(path,{'label':'A1'})

    def test_full_runner_check_only_never_imports_sdk_and_attempts_are_exclusive(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from harvest_ai.pi_staging.wur.validation104_run import check_plan,reserve_job
        import json,hashlib
        project=Path(__file__).resolve().parents[2]
        protocol=project/'harvest_ai/reports/WUR-DETECT-AUDIT-20261101-040224-31fc2e/validation_plan/paired_validation_104.json'
        text=protocol.read_bytes().decode('utf-8');members=json.loads(text)['members'];reused=[123,201,281,316,632,691]
        for m in members:
            w,h=m['exif_oriented_size'];scale=min(640/w,640/h);rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
            m['letterbox']={'original_hw':[h,w],'input_hw':[640,640],'scale_xy':[rw/w,rh/h],'pad_xy':[(640-rw)//2,(640-rh)//2]}
        plan={'protocol_sha256':'96209aa10341f1f5e9a9ddfbfa95eeb7f27a046899eedd1f7d4e1e5eac08efd1','split':'val',
            'scores':{'A':.5,'B':.3},'iou':.7,'task':'detect','hef_sha256':'6cd7f43b1f4d521cde996ee8c1292a7031d157dc874059419c995a60b43ffd35',
            'hef_file':'detect/best.hef','helper_release':'code/helper','native_release':'code/native',
            'bindings':{'detect/best.hef':'6cd7f43b1f4d521cde996ee8c1292a7031d157dc874059419c995a60b43ffd35','code/helper/nms_override.py':'a'*64,'code/native/wur/runner.py':'b'*64},
            'frozen_protocol_text':text,'full104_run_authorized':False,
            'members':members,'reused_ids':reused,'technical_readiness':{'status':'BLOCKED','reason':'UNKNOWN'},
            'reused':{arm:[{'image_id':i,'input_sha256':next(m['expected_npy_input_sha256'] for m in members if m['image_id']==i),'raw_sha256':'b'*64} for i in reused] for arm in ('A','B')},
            'jobs':[{'arm':arm,'image_id':m['image_id']} for arm in ('A','B') for m in members if m['image_id'] not in reused]}
        sdk_before='hailo_platform' in sys.modules
        result=check_plan(plan)
        self.assertEqual(result['planned_A'],98);self.assertFalse(result['execute_allowed'])
        self.assertEqual('hailo_platform' in sys.modules,sdk_before)
        self.assertFalse(check_plan(dict(plan,technical_readiness={'status':'PASS'}))['execute_allowed'])
        import copy
        for mutation in ('member','selected_model','helper_binding','reused_members','protocol_bytes','letterbox'):
            tampered=copy.deepcopy(plan)
            if mutation=='member':tampered['members'][0]['image_id']=99999;tampered['jobs'][0]['image_id']=99999
            elif mutation=='selected_model':tampered['hef_file']='detect/foreign.hef'
            elif mutation=='helper_binding':del tampered['bindings']['code/helper/nms_override.py']
            elif mutation=='reused_members':tampered['reused_ids'][0]=107
            elif mutation=='letterbox':tampered['members'][0]['letterbox']['pad_xy'][1]+=1
            else:tampered['frozen_protocol_text']+=' '
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):check_plan(tampered)
        with TemporaryDirectory() as folder:
            path=Path(folder);reserve_job(path,'A',1,{'input_sha256':'a'*64})
            with self.assertRaises(FileExistsError):reserve_job(path,'A',1,{})
            with self.assertRaises(ValueError):check_plan(plan,path)

        from harvest_ai.reports.score_wur_validation104 import aggregate_records
        new=[{'arm':arm,'image_id':m['image_id'],'inference_source':'SYNTHETIC_TEST_ONLY','detections':[],
            'input_sha256':m['expected_npy_input_sha256'],'raw_sha256':'b'*64,'hef_sha256':plan['hef_sha256']}
            for arm in ('A','B') for m in members if m['image_id'] not in reused]
        old=[{'arm':arm,'image_id':i,'inference_source':'SYNTHETIC_TEST_ONLY','detections':[],
            'input_sha256':next(m['expected_npy_input_sha256'] for m in members if m['image_id']==i),
            'raw_sha256':'b'*64,'hef_sha256':plan['hef_sha256']} for arm in ('A','B') for i in reused]
        result=aggregate_records(plan,new,old,{m['image_id']:[] for m in members})
        self.assertEqual(len(result['per_image']),208);self.assertEqual(result['pose_geometry'],'NOT_RUN')
        self.assertEqual(result['acceptance']['status'],'NOT_APPROVED');self.assertFalse(result['READY_FOR_CUT'])
        with self.assertRaises(ValueError):aggregate_records(plan,new,old+[old[0]],{m['image_id']:[] for m in members})
        for field in ('input_sha256','raw_sha256','hef_sha256'):
            tampered=copy.deepcopy(old);tampered[0][field]='wrong'
            with self.subTest(field=field),self.assertRaises(ValueError):aggregate_records(plan,new,tampered,{m['image_id']:[] for m in members})
        with self.assertRaises(ValueError):aggregate_records(plan,new+old,[],{m['image_id']:[] for m in members})

if __name__=='__main__':unittest.main()
