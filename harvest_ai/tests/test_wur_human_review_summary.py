"""Human summary selection tests; all new event fixtures confined to TemporaryDirectory."""
import sys,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from test_wur_geometry_review import fixture
from wur_human_review_summary import collect,propose


class HumanReviewSummaryTests(unittest.TestCase):
    def save(self,root,value,name='event.json'):
        path=Path(root)/name;path.write_text(json.dumps(value),encoding='utf-8');return path

    def test_latest_is_timestamp_not_filename_and_all_events_survive(self):
        m,a=fixture();b=deepcopy(a);b['decisions'][0].update(review_id=str(uuid4()),reviewed_utc='2026-10-31T12:02:00Z',verdict='GT_CORRECT',notes='Later explicit synthetic fixture')
        with TemporaryDirectory() as tmp:
            later=self.save(tmp,b,'a-first-filename.json');older=self.save(tmp,a,'z-last-filename.json');before=older.read_bytes()
            result=collect([older,later],m)
            self.assertEqual(result['unique_event_count'],2);self.assertEqual(result['cases'][0]['latest_verdict'],'GT_CORRECT')
            self.assertEqual(result['cases'][0]['event_count'],2);self.assertEqual(older.read_bytes(),before)
            self.assertFalse(result['coverage_complete']);self.assertFalse(result['READY_FOR_CUT'])

    def test_same_uuid_snapshots_deduplicate_but_distinct_repeated_events_count(self):
        m,a=fixture();b=deepcopy(a);b['decisions'][0]['review_id']=str(uuid4())
        with TemporaryDirectory() as tmp:
            paths=[self.save(tmp,a,'a.json'),self.save(tmp,a,'b.json'),self.save(tmp,b,'c.json')];result=collect(paths,m)
            self.assertEqual(result['event_occurrences'],3);self.assertEqual(result['unique_event_count'],2)
            self.assertEqual(len(result['events'][0]['sources']),2)
            self.assertIn('REPEATED_EQUIVALENT_EVENT',[w['code'] for w in result['events'][0]['warnings']])

    def test_same_uuid_conflict_cannot_select_latest(self):
        m,a=fixture();b=deepcopy(a);b['decisions'][0]['notes']='Conflicting same UUID'
        with TemporaryDirectory() as tmp:
            result=collect([self.save(tmp,a,'a.json'),self.save(tmp,b,'b.json')],m)
            self.assertEqual(len(result['conflicting_event_ids']),1);self.assertIsNone(result['cases'][0]['latest_verdict'])

    def test_equal_timestamp_disagreement_is_explicit_unknown(self):
        m,a=fixture();b=deepcopy(a);b['decisions'][0].update(review_id=str(uuid4()),verdict='GT_CORRECT')
        with TemporaryDirectory() as tmp:
            result=collect([self.save(tmp,a,'a.json'),self.save(tmp,b,'b.json')],m)
            self.assertIsNone(result['cases'][0]['latest_event_id']);self.assertIn('LATEST_TIMESTAMP_CONFLICT',[w['code'] for w in result['cases'][0]['warnings']])

    def test_foreign_evidence_is_warning_not_an_automatic_rewritten_verdict(self):
        m,a=fixture();a['decisions'][0]['evidence']='image725 / ann21919. Historical fixture mismatch'
        with TemporaryDirectory() as tmp:
            path=self.save(tmp,a);before=path.read_bytes();result=collect([path],m)
            self.assertEqual(result['cases'][0]['latest_verdict'],'UNCLEAR');self.assertEqual(path.read_bytes(),before)
            self.assertEqual(result['events'][0]['warnings'][0]['code'],'EVIDENCE_TARGET_IDENTITY_MISMATCH')

    def test_invalid_envelope_reported_without_promoting_untrusted_verdict(self):
        m,a=fixture();a['bundle_fingerprint']='other dataset'
        with TemporaryDirectory() as tmp:
            result=collect([self.save(tmp,a)],m)
            self.assertEqual(len(result['invalid_files']),1);self.assertEqual(result['cases'],[])

    def test_twenty_proposals_are_unique_validation_no_verdict_and_exclude_reviewed(self):
        m,a=fixture()
        with TemporaryDirectory() as tmp:
            summary=collect([self.save(tmp,a)],m);result=propose(m,summary)
        rows=result['cases'];self.assertEqual(len(rows),20);self.assertEqual(result['split'],'val')
        identities={(r['task'],r['source_image_id'],r['source_annotation_id']) for r in rows}
        self.assertEqual(len(identities),20);self.assertNotIn(('peduncle_pose',457,21651),identities)
        self.assertEqual(sum(r['reason'].startswith('CONTROL') for r in rows),5)
        self.assertTrue(all(r['review_status']=='PROPOSED_UNREVIEWED' and 'verdict' not in r and not r['READY_FOR_CUT'] for r in rows))
        self.assertTrue(all(r['case_id'].startswith('baseline-gt_roi') for r in rows))


if __name__=='__main__':unittest.main()
