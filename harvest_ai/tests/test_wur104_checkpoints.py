"""Synthetic disk fixtures only. Preserve completed inference on resume."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,json,hashlib
from harvest_ai.pi_staging.wur.validation104_checkpoint import plan_digest,commit_completed,reconcile

class ValidationCheckpointTests(unittest.TestCase):
    def fixture(self,root):
        plan={'hef_sha256':'h'*64,'members':[{'image_id':1,'expected_npy_input_sha256':'a'*64}],
              'jobs':[{'arm':'A','image_id':1},{'arm':'B','image_id':1}],'scores':{'A':.5,'B':.3},'iou':.7}
        (root/'plan.json').write_text(json.dumps(plan));(root/'attempts').mkdir()
        return plan

    def complete(self,root,plan):
        folder=root/'results/A-image1';folder.mkdir(parents=True)
        raw=folder/'raw.npz';raw.write_bytes(b'SYNTHETIC_RAW_NOT_REAL')
        record={'arm':'A','image_id':1,'raw_file':'results/A-image1/raw.npz','raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
                'input_sha256':'a'*64,'detections':[]}
        (folder/'prediction.json').write_text(json.dumps(record))
        (root/'attempts/A-image1.json').write_text(json.dumps({'arm':'A','image_id':1,'input_sha256':'a'*64,'requested_score':.5,
            'plan_sha256':plan_digest(plan),'hef_sha256':plan['hef_sha256'],'iou':.7,'status':'ATTEMPT_RESERVED_BEFORE_INFER'}))
        return commit_completed(root,plan,record)

    def test_resume_skips_pass_and_lists_only_unattempted(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
            result=reconcile(root,plan)
            self.assertEqual(result['completed'],[['A',1]])
            self.assertEqual(result['pending'],[['B',1]]);self.assertEqual(result['blocked'],[])

    def test_attempt_without_complete_never_reinferred(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root)
            (root/'attempts/A-image1.json').write_text('{}')
            result=reconcile(root,plan)
            self.assertEqual(result['pending'],[['B',1]]);self.assertEqual(result['blocked'][0]['job'],['A',1])

    def test_tampered_raw_or_foreign_plan_blocks_resume(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
            (root/'results/A-image1/raw.npz').write_bytes(b'tampered')
            self.assertTrue(reconcile(root,plan)['blocked'])
            with self.assertRaises(ValueError):reconcile(root,dict(plan,iou=.6))

    def test_completed_prediction_cannot_retarget_image(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
            p=root/'results/A-image1/prediction.json';record=json.loads(p.read_text());record['image_id']=2;p.write_text(json.dumps(record))
            self.assertTrue(reconcile(root,plan)['blocked'])

    def test_plan_digest_ignores_json_whitespace_only(self):
        self.assertEqual(plan_digest({'a':1,'b':2}),plan_digest({'b':2,'a':1}))
        self.assertNotEqual(plan_digest({'a':1}),plan_digest({'a':2}))

    def test_completion_with_fail_status_is_never_reused(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
            path=root/'results/A-image1/complete.json';doc=json.loads(path.read_text());doc['status']='FAIL';path.write_text(json.dumps(doc))
            self.assertTrue(reconcile(root,plan)['blocked'])

    def test_malformed_completion_schema_is_never_reused(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
            path=root/'results/A-image1/complete.json';doc=json.loads(path.read_text());doc['schema']='foreign';path.write_text(json.dumps(doc))
            self.assertTrue(reconcile(root,plan)['blocked'])

    def test_attempt_requires_plan_model_iou_and_reserved_status(self):
        for mutation in ('plan_sha256','hef_sha256','iou','status'):
            with self.subTest(mutation=mutation),TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);self.complete(root,plan)
                p=root/'attempts/A-image1.json';doc=json.loads(p.read_text())
                if mutation=='plan_sha256':del doc[mutation]
                else:doc[mutation]='wrong'
                p.write_text(json.dumps(doc));self.assertTrue(reconcile(root,plan)['blocked'])

if __name__=='__main__':unittest.main()
