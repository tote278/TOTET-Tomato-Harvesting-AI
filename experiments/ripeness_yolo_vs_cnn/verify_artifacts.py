"""Audit saved experimental evidence without running inference or training."""
import csv
import re
from pathlib import Path
from core import assert_same_boxes, read, sha, write

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs/cnn_v1'


def main():
    locked=read(RUN/'locked.json')
    for name,digest in locked['source_sha256'].items():
        assert sha(HERE/name)==digest, f'Post-lock model/evaluation implementation changed: {name}'
    assert sha(RUN/'best.pt')==locked['cnn_sha256']
    assert sha(HERE/'config.json')==locked['config_sha256']
    assert sha(HERE/'data_v3/manifest.json')==locked['manifest_sha256']
    totals={}
    for split in ['val','test']:
        out=RUN/f'evaluation_{split}'
        m=read(out/'metrics.json')
        with (out/'matched_pairs.csv').open(encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==m['matched_pairs']
        assert len({(r['source_key'],r['detection_id']) for r in rows})==len(rows)
        assert len({r['gt_object_id'] for r in rows})==len(rows)
        assert all(float(r['iou'])>=.5 for r in rows)
        for method in ['A','B']:
            gt_nonripe=[r for r in rows if int(r['gt'])!=0]
            assert len(gt_nonripe)==m[method]['nonripe_denominator']
            assert sum(int(r[method])==0 for r in gt_nonripe)==m[method]['false_ripe_count']
            assert sum(int(r['gt'])==0 and int(r[method])==0 for r in rows)==m[method]['confusion_matrix_rows_gt_columns_prediction'][0][0]
        cache=read(RUN/f'yolo_{split}.json')
        predictions=read(out/'predictions.json')
        for a,b in zip(cache['images'],predictions,strict=True):
            assert a['source_key']==b['source_key']
            assert_same_boxes(a['detections'],b['detections'])
        assert m['cache_sha256']==sha(RUN/f'yolo_{split}.json')
        assert m['locked_sha256']==sha(RUN/'locked.json')
        totals[split]={'images':m['images'],'matched_pairs':len(rows),'same_boxes':'PASS','counts_recomputed_from_csv':'PASS'}
    demo=read(HERE/'demo_val.json')
    reference=next(i for i in read(RUN/'yolo_val.json')['images'] if i['source_sha256']==demo['source_sha256'])
    assert_same_boxes(reference['detections'],demo['detections'])
    links=[]
    for file in ['README.md','REPORT.md']:
        for target in re.findall(r'\]\(([^)]+)\)',(HERE/file).read_text(encoding='utf-8')):
            if '://' not in target and not target.startswith('#'):
                assert (HERE/target).exists(),target
                links.append(target)
    protected=read(HERE/'evidence/protected_after.json')
    assert protected['status']=='PASS'
    hashes={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and 'runtime' not in p.parts
            and p.name!='final_receipt.json'}
    write(HERE/'evidence/final_receipt.json',{'status':'PASS','splits':totals,'demo_same_cached_boxes':'PASS',
          'implementation_matches_pretest_lock':'PASS','local_document_links_checked':len(links),
          'protected_original_files':protected['files'],'artifact_sha256':hashes})
    print('PASS: frozen implementation, CSV denominators, one-to-one pairs, A/B/demo boxes, links, protected bytes;',len(hashes),'artifact hashes')


if __name__=='__main__': main()
