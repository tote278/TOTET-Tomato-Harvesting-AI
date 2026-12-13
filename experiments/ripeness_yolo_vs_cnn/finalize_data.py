"""Publish a new dataset after deterministic exclusion of train near-duplicate candidates.

Uses only image similarity/split membership, never test labels or model outcomes.
Keeps both input preparation and official test membership unchanged.
"""
import argparse
import collections
import shutil
from pathlib import Path
import numpy as np
from core import check_leakage, read, sha, write
from pipeline import CLASSES, csv_write


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=here/'data_v2')
    parser.add_argument('--output',type=Path,default=here/'data_v3')
    args=parser.parse_args()
    manifest=read(args.source/'manifest.json'); audit=read(args.source/'audit.json')
    blocked=set()
    for pair in audit['near_duplicate_candidates']:
        for side in ['a','b']:
            if pair[side+'_split']=='train': blocked.add(pair[side])
    images=manifest['images']; objects=manifest['objects']
    manifest['excluded_near_duplicate_images']=[i for i in images if i['source_key'] in blocked]
    manifest['images']=[i for i in images if i['source_key'] not in blocked]
    manifest['objects']=[o for o in objects if o['source_key'] not in blocked]
    manifest['parent_manifest_sha256']=sha(args.source/'manifest.json')
    manifest['exclusion_policy']='Exclude train endpoints of all cross-split phash<=6 candidates; no test labels or predictions used'
    check_leakage(manifest['images'])
    assert {i['source_key'] for i in manifest['images'] if i['split']=='test'}==set(manifest['official_test_ids'])
    args.output.mkdir(parents=True,exist_ok=False)
    for split in ['train','val']:
        archive=np.load(args.source/f'{split}_crops.npz')
        selected=np.array([o['source_key'] not in blocked for o in objects if o['split']==split])
        assert len(selected)==len(archive['x'])
        np.savez_compressed(args.output/f'{split}_crops.npz',x=archive['x'][selected],y=archive['y'][selected])
        shutil.copy2(args.source/f'{split}_preview.jpg',args.output/f'{split}_preview.jpg')
    write(args.output/'manifest.json',manifest)
    csv_write(args.output/'manifest.csv',manifest['objects'])
    audit['counts']={s:{'images':sum(i['split']==s for i in manifest['images']),
                        'objects':dict(collections.Counter(o['class_name'] for o in manifest['objects'] if o['split']==s))} for s in ['train','val','test']}
    audit['near_duplicate_candidates_before_exclusion']=audit.pop('near_duplicate_candidates')
    audit['near_duplicate_candidates_remaining']=[p for p in audit['near_duplicate_candidates_before_exclusion'] if p['a'] not in blocked and p['b'] not in blocked]
    audit['removed_train_source_keys']=sorted(blocked)
    audit['historical_yolo_near_duplicate_leakage']='FAIL: pre-existing YOLO train image near-duplicates official test image; YOLO unchanged'
    write(args.output/'audit.json',audit)
    print('Published',args.output,audit['counts'],flush=True)


if __name__=='__main__': main()
