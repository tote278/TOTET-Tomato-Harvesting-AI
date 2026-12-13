import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_priority import make_priority_index,pose_correspondence
from wur_dataset import KEYPOINTS,SKELETONS,WurError
from wur_review_stats import summarize_exports


def sample(n=1,task='detect',group='g1',split='train'):
    name='6kp_petiole' if task=='petiole_pose' else '6kp_peduncle'
    source={'id':n,'class_id':3 if task=='petiole_pose' else 2,'class_name':'petiole' if task=='petiole_pose' else 'peduncle',
        'source_category':name,'bbox':[10,10,20,20],'keypoints':[11,11,2,20,20,2,22,22,2,25,25,2,28,28,2,0,0,0],
        'keypoint_names':KEYPOINTS[name],'skeleton':SKELETONS[name]}
    ann=copy.deepcopy(source);ann['bbox']=[0,0,20,20];ann['keypoints']=[1,1,2,10,10,2,12,12,2,15,15,2,18,18,2,0,0,0]
    return {'sample_id':f'{task}:ann{n}' if task!='detect' else f'detect:image{n}','task':task,'source_image_id':n,
        'source_filename':f'{n}.png','source_annotation_ids':[n],'annotations':[ann] if task!='detect' else [source],
        'source_annotations':[source],'width':20 if task!='detect' else 100,'height':20 if task!='detect' else 100,
        'source_width':100,'source_height':100,'crop_xyxy_px':[10,10,30,30] if task!='detect' else None,
        'group_id':group,'split':split,'format_eligible':True,'review_status':'UNKNOWN'}


class PriorityTests(unittest.TestCase):
    def test_clip_and_pair_coverage_without_inventing_reviews(self):
        samples=[sample(1),sample(2),sample(3,'petiole_pose')]
        queue={'derivative_manifest_sha256':'a'*64,'samples':samples}
        repairs=[{'source_image_id':1,'source_annotation_id':1},{'source_image_id':1,'source_annotation_id':99}]
        duplicates={'near_duplicate_candidates':[{'image_a':1,'image_b':2,'phash_distance':3}]}
        result=make_priority_index(queue,repairs,duplicates,seed=7,random_per_stratum=1)
        self.assertEqual(result['clip_annotation_count'],2)
        self.assertEqual(result['entries']['detect:image1']['clipped_annotation_ids'],[1,99])
        self.assertEqual(len(result['pairs']),1)
        self.assertIn('phash_pair',result['entries']['detect:image2']['tags'])
        self.assertNotIn('review_status',result['entries']['detect:image1'])
        self.assertIn('keypoint_unlabelled',result['entries']['petiole_pose:ann3']['tags'])
        self.assertIn('keypoint_edge',result['entries']['petiole_pose:ann3']['tags'])

    def test_random_panel_is_seeded_and_independent_of_input_order(self):
        samples=[sample(i,group=f'g{i%3}') for i in range(1,31)]
        q={'derivative_manifest_sha256':'a'*64,'samples':samples}
        a=make_priority_index(q,[],{},seed=42,random_per_stratum=8)
        q['samples']=list(reversed(samples));b=make_priority_index(q,[],{},seed=42,random_per_stratum=8)
        self.assertEqual(a['panels']['seeded_random'],b['panels']['seeded_random'])
        self.assertEqual(len(a['panels']['seeded_random']),8)
        self.assertEqual(len({e['group_id'] for e in a['entries'].values()}),3)

    def test_pose_comparison_never_swaps_source_point_names(self):
        for task in ('peduncle_pose','petiole_pose'):
            item=sample(3,task);match=pose_correspondence(item)
            self.assertEqual(match['max_coordinate_error_px'],0)
            self.assertEqual(match['keypoint_names'],KEYPOINTS[item['annotations'][0]['source_category']])
        item=sample(3,'petiole_pose');item['annotations'][0]['keypoint_names']=KEYPOINTS['6kp_peduncle']
        with self.assertRaisesRegex(WurError,'keypoint order'):pose_correspondence(item)


class RealReviewStatisticsTests(unittest.TestCase):
    def test_no_exports_means_no_reviewed_samples_and_unknown_rates(self):
        result=summarize_exports([sample(1)],[], 'a'*64)
        self.assertEqual(result['accepted_samples'],0);self.assertEqual(result['rejected_samples'],0)
        self.assertIsNone(result['sample_rejection_rate']);self.assertIsNone(result['confirmed_annotation_error_rate'])
        self.assertEqual(result['benchmark_scene_independence'],'UNKNOWN')

    def test_only_valid_attributed_decisions_count_and_rates_have_denominators(self):
        samples=[sample(1),sample(2)]
        decisions=[{'sample_id':s['sample_id'],'status':status,'reviewer':'actual supplied reviewer','reviewed_utc':'2026-10-30T12:00:00Z',
            'coverage_complete':True,'annotations_verified':True,'reason_code':reason} for s,status,reason in
            ((samples[0],'REVIEWED','accepted'),(samples[1],'REJECTED','bbox_wrong'))]
        export={'schema':'wur_review_decisions_v1','derivative_manifest_sha256':'a'*64,'decisions':decisions}
        result=summarize_exports(samples,[export],'a'*64)
        self.assertEqual(result['accepted_samples'],1);self.assertEqual(result['rejected_samples'],1)
        self.assertEqual(result['sample_rejection_rate'],.5);self.assertEqual(result['confirmed_annotation_error_rate'],.5)
        self.assertEqual(result['by_task']['detect']['decided'],2)

    def test_conflicting_equal_timestamp_exports_are_not_silently_resolved(self):
        item=sample(1);decision={'sample_id':item['sample_id'],'status':'REJECTED','reviewer':'r','reviewed_utc':'2026-10-30T12:00:00Z','reason_code':'duplicate'}
        first={'schema':'wur_review_decisions_v1','derivative_manifest_sha256':'a'*64,'decisions':[decision]}
        second=copy.deepcopy(first);second['decisions'][0]['reason_code']='bbox_wrong'
        with self.assertRaisesRegex(WurError,'conflict'):summarize_exports([item],[first,second],'a'*64)

    def test_missing_reviewer_or_wrong_fingerprint_cannot_be_real_approval(self):
        export={'schema':'wur_review_decisions_v1','derivative_manifest_sha256':'b'*64,'decisions':[]}
        with self.assertRaisesRegex(WurError,'fingerprint'):summarize_exports([sample(1)],[export],'a'*64)

    def test_pair_review_requires_identity_matching_sources_and_actual_observations(self):
        priority={'pairs':[{'pair_id':'p','image_a':1,'image_b':2}]}
        export={'schema':'wur_review_decisions_v1','derivative_manifest_sha256':'a'*64,'decisions':[],
                'pair_decisions':[{'pair_id':'p','verdict':'DIFFERENT_CONTENT','reviewer':None,
                   'reviewed_utc':'2026-10-30T12:00:00Z','viewed_both':False,'image_ids':['wrong','wrong']}]}
        result=summarize_exports([sample(1),sample(2)],[export],'a'*64,priority)
        self.assertEqual(result['pair_verdict_counts'],{});self.assertEqual(len(result['invalid_decisions']),1)
        item=export['pair_decisions'][0];item.update(reviewer='human',viewed_both=True,image_ids=[1,2],observed_image_ids=[1,1])
        result=summarize_exports([sample(1),sample(2)],[export],'a'*64,priority)
        self.assertEqual(result['pair_verdict_counts'],{})

if __name__=='__main__':unittest.main()
