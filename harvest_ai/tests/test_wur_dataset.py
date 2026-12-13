import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from wur_dataset import (CATEGORIES, KEYPOINTS, SKELETONS, WurError, audit_document, clip_bbox,
                         transform_annotation, crop_annotations, group_and_split, phash64)
from PIL import Image


def fixture():
    return {'images': [{'id': 1, 'file_name': 'frame-1.jpg', 'width': 100, 'height': 80}],
            'categories': [{'id': i+20, 'name': name, **({'keypoints': KEYPOINTS[name], 'skeleton': SKELETONS[name]} if name in KEYPOINTS else {})}
                           for i,name in enumerate(CATEGORIES)],
            'annotations': [{'id': 100, 'image_id': 1, 'category_id': 20, 'bbox': [10,10,20,20], 'iscrowd': 0}]}


class WurGeometryTests(unittest.TestCase):
    def test_duplicate_ids_and_orphan_references_are_explicit_errors(self):
        doc=fixture(); doc['annotations'].append(copy.deepcopy(doc['annotations'][0]))
        with self.assertRaisesRegex(WurError,'duplicate annotation'): audit_document(doc)
        doc=fixture();doc['annotations'][0]['image_id']=7
        with self.assertRaisesRegex(WurError,'unknown image'):audit_document(doc)

    def test_name_based_mapping_and_distinct_keypoint_orders(self):
        doc=fixture(); audit_document(doc)
        self.assertNotEqual(KEYPOINTS['6kp_peduncle'],KEYPOINTS['6kp_petiole'])
        self.assertEqual(KEYPOINTS['6kp_peduncle'][3],'Pd_end')
        self.assertEqual(KEYPOINTS['6kp_petiole'][3],'Pd')

    def test_bbox_clip_retains_explicit_repair_and_never_mutates_source(self):
        source=[-2,10,103,20];before=list(source)
        box,repair=clip_bbox(source,100,80)
        self.assertEqual(box,[0.,10.,100.,20.]);self.assertTrue(repair)
        self.assertEqual(source,before)
        with self.assertRaises(WurError):clip_bbox([110,0,2,5],100,80)
        with self.assertRaises(WurError):clip_bbox([0,0,float('nan'),5],100,80)

    def test_pose_crop_transforms_visible_points_and_zeros_unlabelled(self):
        ann={'bbox':[20,10,40,40],'keypoints':[20,10,2,60,50,1,99,79,0,30,20,2,40,30,2,50,40,2]}
        row=transform_annotation(ann,(10,0,80,60),0,pose=True)
        self.assertAlmostEqual(row[5],10/70);self.assertAlmostEqual(row[6],10/60)
        self.assertEqual(row[7],2);self.assertEqual(row[11:14],[0.,0.,0])

    def test_crop_includes_all_contained_same_class_objects_and_rejects_partial(self):
        a={'id':1,'bbox':[20,20,20,20]};b={'id':2,'bbox':[50,50,10,10]}
        self.assertEqual(len(crop_annotations([a,b],(10,10,70,70))),2)
        with self.assertRaisesRegex(WurError,'partial same-class'):crop_annotations([a,b],(10,10,55,70))

    def test_duplicate_connections_and_sequences_never_cross_splits(self):
        records=[{'source_image_id':i,'file_name':f'frame-{i}_color.jpg' if i<3 else f'other{i}.jpg',
                  'sha256':str(i),'pixel_sha256':str(i),'phash':i*100000} for i in range(7)]
        groups,pairs=group_and_split(records,near_distance=0)
        byid={x['source_image_id']:x for x in groups}
        self.assertEqual(byid[0]['split'],byid[2]['split'])
        self.assertEqual(byid[0]['group_id'],byid[2]['group_id'])
        self.assertEqual(set(x['split'] for x in groups),{'train','val','test'})

    def test_phash_identical_pixels_match(self):
        image=Image.new('RGB',(40,40),'red')
        self.assertEqual(phash64(image),phash64(image.copy()))

    def test_group_assignment_keeps_pose_support_in_all_three_splits_when_possible(self):
        records=[{'source_image_id':i,'file_name':f'independent_{i}.jpg','sha256':str(i),
                  'pixel_sha256':str(i),'phash':i*100000,
                  'feature_counts':{'peduncle':0 if i==2 else 1}} for i in range(7)]
        assignments,_=group_and_split(records,near_distance=0)
        for split in ('train','val','test'):
            self.assertGreater(sum(records[i]['feature_counts']['peduncle'] for i,a in enumerate(assignments) if a['split']==split),0)


if __name__=='__main__':unittest.main()
