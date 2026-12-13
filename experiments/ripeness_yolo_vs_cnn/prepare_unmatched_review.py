"""Produce blind validation review images from frozen boxes, without model calls."""
import csv
import hashlib
import html
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GATES=HERE/'runs/gates_val_v1'
CNN=HERE/'runs/cnn_v1'
OUT=HERE/'runs/gates_val_v1_unmatched_review'
FIELDS=['case_id','source_key','detection_id','asset_status','box_verdict','ripeness_verdict','duplicate_reference_detection_id','reviewer','reviewed_at','notes']
BOX_OPTIONS=['SINGLE_FRUIT','DUPLICATE','POOR_LOCALIZATION','BACKGROUND','UNCLEAR']
RIPENESS_OPTIONS=['RIPE','PARTIAL','GREEN','UNKNOWN','NOT_APPLICABLE']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csv_write(path,rows,fields=None):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def snapshot():
    result={}
    for name in ['laboro_little','datasets/cherry_tomato','runs/detect/cherry_yolo11n',
                 'experiments/ripeness_yolo_vs_cnn/runs/cnn_v1','experiments/ripeness_yolo_vs_cnn/runs/gates_val_v1',
                 'experiments/ripeness_yolo_vs_cnn/data_v3']:
        for p in (ROOT/name).rglob('*'):
            if p.is_file():
                s=p.stat(); result[p.relative_to(ROOT).as_posix()]={'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    return result


def select_cases(rows,cache,pairs,predictions,rule):
    detections={(i['source_key'],d['detection_id']):(i,d) for i in cache['images'] for d in i['detections']}
    probs={(i['source_key'],d['detection_id']):d for i in predictions for d in i['detections']}
    matched={(p['source_key'],int(p['detection_id'])) for p in pairs}
    if len(detections)!=len(rows) or len(probs)!=len(rows): raise ValueError('Input count mismatch')
    seen=set(); selected=[]
    for row in rows:
        key=(row['source_key'],int(row['detection_id']))
        if key in seen or key not in detections: raise ValueError('Duplicate/missing identity')
        seen.add(key)
        image,d=detections[key]; c=probs[key]
        if not key[0].startswith('train:') or key[0] in {'train:185','train:226','train:242','train:187'}:
            raise ValueError('Forbidden split/V4.1 identity')
        if json.loads(row['xyxy'])!=d['xyxy'] or d['xyxy']!=c['xyxy'] or row['source_sha256']!=image['source_sha256']:
            raise ValueError('Box/source mismatch')
        if int(row['class_id'])!=d['class_id'] or float(row['score'])!=d['score']:
            raise ValueError('YOLO score/class mismatch')
        if int(row['cnn_class_id'])!=c['cnn_class_id'] or float(row['cnn_ripe_probability'])!=c['cnn_probabilities'][0]:
            raise ValueError('CNN score/class mismatch')
        if (key in matched)!=(row['gt']!='') or (key not in matched and (row['gt_object_id'] or row['iou'])):
            raise ValueError('Cached matching differs')
        b=d['class_id']==0 and d['score']>=rule['rules']['B']['threshold']
        cc=d['class_id']==0 and c['cnn_class_id']==0 and c['cnn_probabilities'][0]>=rule['rules']['C']['threshold']
        if b!=(row['B']=='fully_ripe') or cc!=(row['C']=='fully_ripe'): raise ValueError('Locked rule differs')
        if key not in matched and b!=cc: selected.append(row)
    return selected


def bounds(box,size):
    if len(box)!=4 or any(not math.isfinite(v) for v in box): raise ValueError('Invalid bbox')
    x1,y1,x2,y2=box; w,h=size
    if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError('Box outside oriented image')
    return [max(0,math.floor(x1)),max(0,math.floor(y1)),min(w,math.ceil(x2)),min(h,math.ceil(y2))]


def draw_box(image,box,label,color,width):
    d=ImageDraw.Draw(image)
    d.rectangle(box,outline='black',width=width+4)
    d.rectangle(box,outline=color,width=width)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',max(18,round(image.width/70)))
    tb=d.textbbox((0,0),label,font=font); tw=tb[2]+8; th=tb[3]+8
    x=min(max(0,box[0]),max(0,image.width-tw)); y=max(0,box[1]-th)
    d.rectangle([x,y,x+tw,y+th],fill='black'); d.text((x+4,y),label,font=font,fill='white')


def render_case(im,box,case_id,folder,all_boxes,target_id):
    b=bounds(box,im.size)
    context=im.copy(); draw_box(context,box,case_id,'#00e5ff',max(3,im.width//450))
    context.save(folder/'context.jpg',quality=94)
    exact=im.crop(b); exact.save(folder/'crop_native.png')
    factor=min(8.,max(1.,800/max(exact.size)))
    large=exact.resize((round(exact.width*factor),round(exact.height*factor)),Image.Resampling.LANCZOS)
    large.save(folder/'crop_large.png')
    # Local context includes neighboring fruit without changing the selected bbox.
    w=b[2]-b[0]; h=b[3]-b[1]
    neighborhood=[max(0,b[0]-w),max(0,b[1]-h),min(im.width,b[2]+w),min(im.height,b[3]+h)]
    local=im.crop(neighborhood)
    shifted=[box[0]-neighborhood[0],box[1]-neighborhood[1],box[2]-neighborhood[0],box[3]-neighborhood[1]]
    draw_box(local,shifted,case_id,'#00e5ff',max(2,local.width//300))
    local.save(folder/'neighborhood.jpg',quality=95)
    return {'crop_bounds_xyxy_floor_ceil':b,'native_crop_size':list(exact.size),'large_crop_size':list(large.size),
            'upscale_factor':factor,'neighborhood_bounds_xyxy':neighborhood,
            'assets':{n:sha(folder/n) for n in ['context.jpg','crop_native.png','crop_large.png','neighborhood.jpg']}}


def source_path(key):
    # Resolve only within prepared validation filenames, never open mixed manifest/COCO.
    image_id=int(key.split(':')[1])
    found=list((ROOT/'datasets/cherry_tomato/images/val').glob(f'train_{image_id:06d}_*'))
    if len(found)!=1: raise ValueError('Validation source filename missing/ambiguous')
    stem=found[0].stem.split('_',2)[2]
    originals=[p for p in (ROOT/'laboro_little/train').glob(stem+'.*') if p.is_file()]
    if len(originals)!=1: raise ValueError('Original image missing/ambiguous')
    return originals[0],found[0]


def verified_rgb(source,prepared,expected_sha):
    if sha(source)!=expected_sha: raise ValueError('Source SHA mismatch')
    with Image.open(source) as raw:
        im=ImageOps.exif_transpose(raw).convert('RGB')
    with Image.open(prepared) as normalized:
        if normalized.size!=im.size: raise ValueError('Oriented dimensions differ from validation image')
    return im


def make_gallery(cases):
    cards=[]
    for c in cases:
        ident=c['case_id']; folder='cases/'+ident
        if c['asset_status']=='PASS':
            assets=f'''<div class="images"><a href="{folder}/context.jpg" target="_blank"><img loading="lazy" src="{folder}/context.jpg" alt="Ảnh ngữ cảnh {ident}"></a><a href="{folder}/crop_large.png" target="_blank"><img loading="lazy" src="{folder}/crop_large.png" alt="Crop {ident}"></a></div>
<p><a href="{folder}/neighborhood.jpg" target="_blank">Vùng lân cận</a> · <a href="{folder}/crop_native.png" target="_blank">Crop pixel gốc</a> · <a href="references/{c['source_key'].replace(':','_')}.jpg" target="_blank">Mọi box chỉ có ID</a></p>'''
        else: assets='<p class="blocked">BLOCKED: '+html.escape(c['blocker'])+'</p>'
        cards.append(f'''<article id="{ident}"><h2>{ident}</h2><p>{c['source_key']} · box #{c['detection_id']} · {c['asset_status']}</p>{assets}<p>Điền hai verdict độc lập trong review.csv. Không suy độ chín từ việc ca này có mặt trong gallery.</p></article>''')
    markup='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Rà soát box validation</title>
<style>body{font:17px system-ui;max-width:1450px;margin:auto;padding:24px;color:#172b38;background:#f1f4f5}header,article{background:white;padding:22px;margin:20px 0;border-radius:9px}.images{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}.images img{width:100%;height:650px;object-fit:contain;background:#20272b}a{color:#075c99}nav{display:flex;flex-wrap:wrap;gap:14px}h2{margin-top:0}article{scroll-margin-top:10px}.blocked{color:#9c201b}@media(max-width:800px){.images{grid-template-columns:1fr}.images img{height:450px}}</style>
<header><h1>Rà soát box validation</h1><p>Box mục tiêu được tô cyan. Màu viền chỉ chỉ vị trí, không biểu thị độ chín. Bấm ảnh để mở kích thước đầy đủ. Crop phóng lớn không tạo thêm chi tiết thật.</p><p><a href="review.csv" download>Tải CSV review trống</a> · <a href="REVIEW_GUIDE.md">Hướng dẫn hai câu hỏi</a></p><p>Gallery không lưu verdict. Mở CSV, ghi reviewer/thời gian, lưu thành bản mới. Không sửa GT hoặc metric nguồn.</p><nav>NAV</nav></header>CARDS</html>'''
    (OUT/'review/gallery.html').write_text(markup.replace('NAV',''.join(f'<a href="#{c["case_id"]}">{c["case_id"]}</a>' for c in cases)).replace('CARDS',''.join(cards)),encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'evidence').mkdir(); (OUT/'comparison').mkdir(); (OUT/'review/cases').mkdir(parents=True); (OUT/'review/references').mkdir()
    write(OUT/'evidence/protected_before.json',snapshot())
    (OUT/'evidence/CHECKPOINT.before.md').write_bytes((ROOT/'CHECKPOINT.md').read_bytes())
    inputs=[GATES/'selected_predictions.csv',GATES/'rule_locked.json',CNN/'yolo_val.json',CNN/'evaluation_val/predictions.json',CNN/'evaluation_val/matched_pairs.csv']
    seal=read(GATES/'verification.json'); oldseal=read(HERE/'evidence/final_receipt.json')
    for p in inputs:
        expected=seal['artifact_sha256'][p.name] if p.parent==GATES else oldseal['artifact_sha256'][p.relative_to(HERE).as_posix()]
        if sha(p)!=expected: raise ValueError('Frozen input changed: '+str(p))
    rows=list(csv.DictReader((GATES/'selected_predictions.csv').open(encoding='utf-8-sig')))
    pairs=list(csv.DictReader((CNN/'evaluation_val/matched_pairs.csv').open(encoding='utf-8')))
    cache=read(CNN/'yolo_val.json'); rule=read(GATES/'rule_locked.json')
    selected=select_cases(rows,cache,pairs,read(CNN/'evaluation_val/predictions.json'),rule)
    counts=Counter('C-only' if r['C']=='fully_ripe' else 'B-only' for r in selected)
    write(OUT/'evidence/cohort_check.json',{'expected':{'C-only':24,'B-only':5},'actual':dict(counts),'unique_ids':len({(r['source_key'],r['detection_id']) for r in selected}),
          'status':'PASS' if counts=={'C-only':24,'B-only':5} and len(selected)==29 else 'FAIL','matching_rerun':False})
    if counts!={'C-only':24,'B-only':5} or len(selected)!=29: raise ValueError('Cohort differs from expected; see evidence')
    # Shuffle independently of method/score; stable IDs carry no group encoding.
    selected.sort(key=lambda r:(r['source_key'],int(r['detection_id']))); random.Random(20261117).shuffle(selected)
    images={i['source_key']:i for i in cache['images']}; loaded={}; cases=[]; comparison=[]; opened={}
    for index,row in enumerate(selected,1):
        case_id=f'UR-{index:03d}'; key=row['source_key']; box=json.loads(row['xyxy']); folder=OUT/'review/cases'/case_id; folder.mkdir()
        case={'case_id':case_id,'source_key':key,'detection_id':int(row['detection_id']),'xyxy':box,'source_sha256':row['source_sha256'],'asset_status':'BLOCKED','blocker':''}
        try:
            if key not in loaded:
                source,prepared=source_path(key)
                digest=sha(source); opened[source.relative_to(ROOT).as_posix()]=digest
                im=verified_rgb(source,prepared,row['source_sha256'])
                reference=im.copy()
                for d in images[key]['detections']:
                    bounds(d['xyxy'],im.size)
                    draw_box(reference,d['xyxy'],f'#{d["detection_id"]}','#dddddd',max(2,im.width//700))
                reference.save(OUT/'review/references'/f'{key.replace(":","_")}.jpg',quality=94)
                loaded[key]=(im,source)
            im,source=loaded[key]
            case.update(source_path=source.relative_to(ROOT).as_posix(),oriented_size=list(im.size))
            case.update(render_case(im,box,case_id,folder,images[key]['detections'],case['detection_id']))
            case['asset_status']='PASS'
        except (OSError,ValueError) as exc:
            case['blocker']=str(exc)
        cases.append(case)
        comparison.append({'case_id':case_id,'source_key':key,'detection_id':case['detection_id'],'group':'C-only' if row['C']=='fully_ripe' else 'B-only',
                           'B':row['B'],'C':row['C'],'yolo_score':row['score'],'cnn_ripe_probability':row['cnn_ripe_probability'],
                           'cnn_class_id':row['cnn_class_id'],'B_threshold':rule['rules']['B']['threshold'],'C_threshold':rule['rules']['C']['threshold']})
        print(case_id,key,case['detection_id'],case['asset_status'],flush=True)
    write(OUT/'review/cases.json',cases)
    reference_rows=[{'source_key':key,'detection_id':d['detection_id'],'xyxy':d['xyxy']} for key in sorted(loaded) for d in images[key]['detections']]
    csv_write(OUT/'review/reference_boxes.csv',reference_rows)
    csv_write(OUT/'review/review.csv',[{f:(c.get(f,'') if f in FIELDS[:4] else '') for f in FIELDS} for c in cases],FIELDS)
    csv_write(OUT/'comparison/BC_lookup.csv',comparison)
    make_gallery(cases)
    write(OUT/'evidence/input_hashes.json',{str(p.relative_to(ROOT).as_posix()):sha(p) for p in inputs})
    write(OUT/'evidence/source_hashes.json',opened)
    write(OUT/'evidence/build.json',{'cases':len(cases),'ready':sum(c['asset_status']=='PASS' for c in cases),'blocked':sum(c['asset_status']=='BLOCKED' for c in cases),
          'source_images':len(loaded),'model_forwards':0,'training_steps':0,'official_test_content_reads':0,'review_verdicts_created':0,
          'unmatched_causes':'UNKNOWN','group_counts':dict(counts),'PROTOCOL_PENDING':True,'READY_FOR_CUT':False,'execution_authorized':False})


if __name__=='__main__': main()
