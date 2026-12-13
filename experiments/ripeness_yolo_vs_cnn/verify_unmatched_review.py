"""Check review assets without loading models, test data or modifying verdicts."""
import csv
import hashlib
import io
from html.parser import HTMLParser
from pathlib import Path
from PIL import Image
from prepare_unmatched_review import (HERE,ROOT,GATES,CNN,OUT,FIELDS,read,write,sha,snapshot,
                                     source_path,verified_rgb,bounds,draw_box)


def verify_assets():
    cases=read(OUT/'review/cases.json')
    cache=read(CNN/'yolo_val.json')
    lookup={(i['source_key'],d['detection_id']):d for i in cache['images'] for d in i['detections']}
    assert len(cases)==len({c['case_id'] for c in cases})==len({(c['source_key'],c['detection_id']) for c in cases})==29
    table=list(csv.DictReader((OUT/'review/review.csv').open(encoding='utf-8-sig')))
    assert len(table)==29 and list(table[0])==FIELDS
    loaded={}; examined=0
    for c,r in zip(cases,table,strict=True):
        assert r['case_id']==c['case_id'] and r['source_key']==c['source_key'] and int(r['detection_id'])==c['detection_id']
        assert all(r[f]=='' for f in FIELDS[4:]), 'Human fields must remain blank in delivered template'
        assert c['xyxy']==lookup[(c['source_key'],c['detection_id'])]['xyxy']
        assert not ({'class_id','cnn_class_id','score','B','C','group','gt'} & set(c))
        if c['asset_status']=='BLOCKED': assert c['blocker']; continue
        key=c['source_key']
        if key not in loaded:
            source,prepared=source_path(key)
            loaded[key]=verified_rgb(source,prepared,c['source_sha256'])
        im=loaded[key]; folder=OUT/'review/cases'/c['case_id']
        assert list(im.size)==c['oriented_size']
        b=bounds(c['xyxy'],im.size); assert b==c['crop_bounds_xyxy_floor_ceil']
        expected=im.crop(b)
        with Image.open(folder/'crop_native.png') as cut:
            assert cut.size==expected.size and cut.tobytes()==expected.tobytes()
        with Image.open(folder/'crop_large.png') as large:
            target=expected.resize(tuple(c['large_crop_size']),Image.Resampling.LANCZOS)
            assert large.size==target.size and large.tobytes()==target.tobytes()
        context=im.copy(); draw_box(context,c['xyxy'],c['case_id'],'#00e5ff',max(3,im.width//450))
        buf=io.BytesIO(); context.save(buf,format='JPEG',quality=94)
        assert hashlib.sha256(buf.getvalue()).hexdigest()==sha(folder/'context.jpg')
        for name,digest in c['assets'].items(): assert sha(folder/name)==digest
        examined+=1
    gallery=(OUT/'review/gallery.html').read_text(encoding='utf-8')
    for word in ['fully_ripe','NEEDS_REOBSERVATION','C-only','B-only','cnn_','BC_lookup','score','comparison/']:
        assert word not in gallery,word
    assert all(f'id="{c["case_id"]}"' in gallery for c in cases)
    class Links(HTMLParser):
        links=[]
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in ('href','src'): self.links.append(value)
    parser=Links(); parser.feed(gallery)
    for link in parser.links:
        if link.startswith('#'): assert f'id="{link[1:]}"' in gallery
        else: assert (OUT/'review'/link).is_file(),link
    refs=list(csv.DictReader((OUT/'review/reference_boxes.csv').open(encoding='utf-8-sig')))
    assert len(refs)==sum(len(i['detections']) for i in cache['images'] if i['source_key'] in loaded)
    import json
    for r in refs: assert json.loads(r['xyxy'])==lookup[(r['source_key'],int(r['detection_id']))]['xyxy']
    return {'cases':29,'pixel_verified_cases':examined,'blank_verdict_rows':29,'unique_source_images':len(loaded),'blind_gallery':'PASS',
            'local_gallery_links_checked':len(parser.links),'reference_box_rows_verified':len(refs)}


def main():
    result=verify_assets()
    before=read(OUT/'evidence/protected_before.json'); after=snapshot()
    assert before==after, 'Old file metadata changed'
    for name,digest in read(OUT/'evidence/input_hashes.json').items(): assert sha(ROOT/name)==digest
    rule=read(GATES/'rule_locked.json')
    assert sha(CNN/'best.pt')==rule['cnn_sha256']
    assert sha(ROOT/'runs/detect/cherry_yolo11n/weights/best.pt')==rule['yolo_sha256']
    assert (ROOT/'CHECKPOINT.md').read_bytes().endswith((OUT/'evidence/CHECKPOINT.before.md').read_bytes())
    # All old gate-run files can be rehashed: this namespace contains no official-test inputs.
    old=read(GATES/'verification.json')['artifact_sha256']
    for name,digest in old.items(): assert sha(GATES/name)==digest,name
    result.update(status='PASS',old_metadata_files_unchanged=len(before),old_gate_run_hashes_verified=len(old),
                  input_model_rule_sha_verified=True,checkpoint_history_preserved=True,
                  official_test_content_reads=0,model_forwards=0,unmatched_causes='UNKNOWN',
                  preservation_limit='Old trees size/mtime; SHA checks models, input validation and old gate artifacts; no official-test content rehash')
    result['artifact_sha256']={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='verification.json'}
    result['implementation_sha256']={n:sha(HERE/n) for n in ['prepare_unmatched_review.py','verify_unmatched_review.py','test_unmatched_review.py']}
    write(OUT/'evidence/verification.json',result)
    print({k:v for k,v in result.items() if k not in ['artifact_sha256','implementation_sha256']})


if __name__=='__main__': main()
