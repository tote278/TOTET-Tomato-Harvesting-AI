"""Local WUR structural derivative: provenance, geometry, grouping, previews and validation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

HARVEST = Path(__file__).resolve().parents[1]
WORKSPACE = HARVEST.parent
RAW = HARVEST / 'datasets/raw/wur_tomato_greenhouse_v1'
DEFAULT_OUTPUT = HARVEST / 'datasets/normalized/wur_structural'
COMMIT = '23aaed91f04daf6871b145f25635e08ce9312710'
CATEGORIES = ['tomato', 'MainStem', '6kp_peduncle', '6kp_petiole']
DETECT_NAMES = ['tomato', 'main_stem', 'peduncle', 'petiole']
KEYPOINTS = {'6kp_peduncle': ['Mtop','JP','Mdown','Pd_end','edge','Pd'],
             '6kp_petiole': ['Mtop','JP','Mdown','Pd','edge','Pd_end']}
SKELETONS = {'6kp_peduncle': [[1,2],[2,3],[2,5],[4,6],[5,6]],
             '6kp_petiole': [[1,2],[2,3],[2,5],[4,5],[4,6]]}
TASKS = {'detect': {'names': DETECT_NAMES, 'pose': False},
         'peduncle_pose': {'names':['peduncle'], 'pose':True, 'source_category':'6kp_peduncle'},
         'petiole_pose': {'names':['petiole'], 'pose':True, 'source_category':'6kp_petiole'}}
COLORS = ['#efad25','#bd66e2','#1eacd3','#ed5680']


class WurError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit_document(doc):
    for field in ('images','annotations','categories'):
        if not isinstance(doc.get(field),list): raise WurError(f'COCO {field} must be a list')
        ids=[x.get('id') for x in doc[field]]
        if any(type(x) is not int for x in ids): raise WurError(f'invalid {field} id')
        if len(ids)!=len(set(ids)): raise WurError(f'duplicate {field[:-1]} id')
    images={x['id']:x for x in doc['images']}; categories={x['id']:x for x in doc['categories']}
    if Counter(c['name'] for c in categories.values())!=Counter(CATEGORIES): raise WurError('unexpected source category names')
    names=[i['file_name'] for i in images.values()]
    if len(names)!=len(set(names)): raise WurError('duplicate COCO image filename')
    for im in images.values():
        if Path(im['file_name']).name!=im['file_name']: raise WurError('unsafe source filename')
        if any(type(im.get(k)) is not int or im[k]<=0 for k in ('width','height')): raise WurError('invalid COCO dimensions')
    for category in categories.values():
        name=category['name']
        if name in KEYPOINTS:
            if category.get('keypoints')!=KEYPOINTS[name]: raise WurError(f'{name}: keypoint order changed')
            skeleton=category.get('skeleton',[])
            if not all(len(edge)==2 and all(type(i) is int and 1<=i<=6 for i in edge) for edge in skeleton):
                raise WurError(f'{name}: invalid skeleton')
            if skeleton!=SKELETONS[name]:raise WurError(f'{name}: source skeleton changed')
    for ann in doc['annotations']:
        if ann.get('image_id') not in images: raise WurError(f'annotation {ann["id"]}: unknown image')
        if ann.get('category_id') not in categories: raise WurError(f'annotation {ann["id"]}: unknown category')
    return images,categories


def clip_bbox(box,width,height):
    if not isinstance(box,(list,tuple)) or len(box)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box):
        raise WurError('bbox must contain four finite numbers')
    x,y,w,h=map(float,box)
    if w<=0 or h<=0: raise WurError('bbox has nonpositive area')
    left,top,right,bottom=max(0.,x),max(0.,y),min(float(width),x+w),min(float(height),y+h)
    if right<=left or bottom<=top: raise WurError('bbox has no visible intersection with image')
    result=[left,top,right-left,bottom-top]
    repair=None
    if any(abs(a-b)>1e-7 for a,b in zip(result,box)):
        repair={'operation':'bbox_intersection_with_image', 'source_bbox':list(box), 'derivative_bbox':result,
                'visible_area_fraction':(result[2]*result[3])/(w*h)}
    return result,repair


def validate_keypoints(values,width,height):
    if not isinstance(values,list) or len(values)!=18: raise WurError('pose requires six x/y/visibility triples')
    for x,y,v in zip(values[0::3],values[1::3],values[2::3]):
        if any(isinstance(n,bool) or not isinstance(n,(int,float)) or not math.isfinite(n) for n in (x,y,v)):
            raise WurError('nonfinite/invalid keypoint')
        if v not in (0,1,2): raise WurError('keypoint visibility must be 0/1/2')
        if v and not (0<=x<=width and 0<=y<=height): raise WurError('labelled keypoint outside oriented image')


def transform_annotation(ann,crop,class_id,pose=False):
    left,top,right,bottom=crop; width,height=right-left,bottom-top
    x,y,w,h=ann['bbox']
    if min(width,height,w,h)<=0 or x<left-1e-6 or y<top-1e-6 or x+w>right+1e-6 or y+h>bottom+1e-6:
        raise WurError('bbox not fully contained by crop')
    row=[class_id,((x-left)+w/2)/width,((y-top)+h/2)/height,w/width,h/height]
    if pose:
        for px,py,v in zip(ann['keypoints'][0::3],ann['keypoints'][1::3],ann['keypoints'][2::3]):
            if v==0: row.extend([0.,0.,0]);continue
            if not (left<=px<=right and top<=py<=bottom): raise WurError('labelled keypoint outside ROI')
            row.extend([(px-left)/width,(py-top)/height,int(v)])
    return row


def crop_annotations(annotations,crop):
    left,top,right,bottom=crop; output=[]
    for ann in annotations:
        x,y,w,h=ann['bbox']
        intersection=max(0,min(right,x+w)-max(left,x))*max(0,min(bottom,y+h)-max(top,y))
        if intersection<=1e-8: continue
        if x<left-1e-6 or y<top-1e-6 or x+w>right+1e-6 or y+h>bottom+1e-6:
            raise WurError(f'partial same-class object {ann["id"]} intersects ROI')
        output.append(ann)
    return output


def phash64(image):
    gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float)
    n=np.arange(32); k=np.arange(8)[:,None]
    basis=np.cos(np.pi*(2*n+1)*k/64)
    low=basis@gray@basis.T
    values=low.flatten(); median=float(np.median(values[1:]));bits=values>median;bits[0]=False
    value=0
    for bit in bits: value=(value<<1)|int(bit)
    return value


def collection_family(filename):
    if m:=re.match(r'col_(\d{4}-\d{2}-\d{2})-',filename): return 'capture_date:'+m[1]
    if re.match(r'^\d{19}_color',filename): return 'timestamp_sequence_family'
    if re.match(r'^test_jordy_frame-\d+',filename): return 'sequence:test_jordy'
    if re.match(r'^frame-\d+',filename): return 'sequence:frame'
    if m:=re.match(r'^\d+-(\d+)-(\d+)_color',filename): return 'grid_sequence:'+m[1]+'-'+m[2]
    return 'unknown:'+filename


def group_and_split(records,near_distance=6):
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    for field in ('sha256','pixel_sha256','collection_family'):
        seen={}
        for i,rec in enumerate(records):
            value=collection_family(rec['file_name']) if field=='collection_family' else rec[field]
            if value in seen:union(i,seen[value])
            else:seen[value]=i
    pairs=[]
    for i,a in enumerate(records):
        for j in range(i):
            b=records[j];distance=(int(a['phash'])^int(b['phash'])).bit_count()
            if distance<=near_distance:
                union(i,j);pairs.append({'image_a':a['source_image_id'],'image_b':b['source_image_id'],'phash_distance':distance})
    components=defaultdict(list)
    for i in range(len(records)):components[find(i)].append(i)
    parts=sorted(components.values(),key=lambda ids:(-len(ids),str(records[ids[0]]['source_image_id'])))
    assignments={};counts=Counter(); targets={'train':.7,'val':.15,'test':.15};chosen=[]
    for n,ids in enumerate(parts):
        split=['train','val','test'][n] if n<3 else min(targets,key=lambda s:counts[s]/targets[s])
        chosen.append(split);counts[split]+=len(ids)
    features=sorted({key for rec in records for key in rec.get('feature_counts',{})})
    vectors=np.asarray([[len(ids)]+[sum(records[i].get('feature_counts',{}).get(key,0) for i in ids) for key in features] for ids in parts],dtype=float)
    def score(choices):
        totals=np.maximum(vectors.sum(axis=0),1.)
        matrix=np.asarray([sum((vectors[i] for i,s in enumerate(choices) if s==split),np.zeros(len(totals))) for split in targets])
        missing=int(np.sum(matrix==0))
        target=np.asarray(list(targets.values()))[:,None]
        return 1000*missing+float(np.sum((matrix/totals-target)**2))
    # Deterministic local moves/swaps balance class support without splitting a component.
    for _ in range(30):
        best=chosen;best_score=score(chosen)
        for i in range(len(parts)):
            for split in targets:
                proposal=chosen.copy();proposal[i]=split;value=score(proposal)
                if value<best_score-1e-12:best,best_score=proposal,value
            for j in range(i):
                proposal=chosen.copy();proposal[i],proposal[j]=proposal[j],proposal[i];value=score(proposal)
                if value<best_score-1e-12:best,best_score=proposal,value
        if best==chosen:break
        chosen=best
    for n,ids in enumerate(parts):
        split=chosen[n]
        group='group-'+hashlib.sha256('|'.join(sorted(str(records[i]['source_image_id']) for i in ids)).encode()).hexdigest()[:12]
        for i in ids:assignments[i]={'source_image_id':records[i]['source_image_id'],'group_id':group,'split':split,
            'filename_family':collection_family(records[i]['file_name'])}
    return [assignments[i] for i in range(len(records))],pairs


def image_url(path):
    return '/'+Path(path).resolve().relative_to(WORKSPACE).as_posix()


def label_text(rows):
    return ''.join(str(int(row[0]))+' '+' '.join(f'{float(value):.10f}' for value in row[1:])+'\n' for row in rows)


def write_task_yaml(root,final_root,task):
    spec=TASKS[task]
    config={'path':str((final_root/task).resolve()),'train':'images/train','val':'images/val','test':'images/test','names':spec['names']}
    if spec['pose']:
        name=spec['source_category'];config.update(kpt_shape=[6,3],flip_idx=list(range(6)),kpt_names={0:KEYPOINTS[name]})
    (root/task/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')


def _font(size):
    for path in ('C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).exists():return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def preview(image,record,destination):
    canvas=image.convert('RGB').copy();scale=min(1.,1500/canvas.width)
    if scale<1:canvas=canvas.resize((round(canvas.width*scale),round(canvas.height*scale)))
    draw=ImageDraw.Draw(canvas);font=_font(max(12,round(14*scale)))
    for ann in record['annotations']:
        x,y,w,h=ann['bbox'];color=COLORS[ann['class_id']]
        draw.rectangle((x*scale,y*scale,(x+w)*scale,(y+h)*scale),outline=color,width=2)
        draw.text((x*scale,max(0,y*scale-15)),f'{ann["class_name"]} #{ann["id"]}',font=font,fill=color,stroke_width=1,stroke_fill='black')
        points=ann.get('keypoints',[])
        for a,b in ann.get('skeleton',[]):
            i,j=(a-1)*3,(b-1)*3
            if points[i+2] and points[j+2]:draw.line((points[i]*scale,points[i+1]*scale,points[j]*scale,points[j+1]*scale),fill=color,width=3)
        for n,(x,y,v) in enumerate(zip(points[0::3],points[1::3],points[2::3])):
            if v:
                x,y=x*scale,y*scale;draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='white')
                draw.text((x+4,y+2),ann['keypoint_names'][n]+f' v={v}',font=font,fill='white',stroke_width=1,stroke_fill='black')
    header=Image.new('RGB',(canvas.width,92),(20,25,32));d=ImageDraw.Draw(header)
    d.text((10,7),f'WUR {COMMIT[:7]} | source image {record["source_image_id"]} | {record["file_name"]}',font=_font(15),fill='white')
    d.text((10,31),'tomato: no ripeness | main_stem | peduncle: cluster stalk | petiole: leaf stalk',font=_font(13),fill='white')
    d.text((10,54),'Source keypoint names/order retained. No individual-fruit pedicel / cut labels. REVIEW: UNKNOWN',font=_font(12),fill='white')
    out=Image.new('RGB',(canvas.width,canvas.height+92));out.paste(header);out.paste(canvas,(0,92));out.save(destination,quality=92)


def verify_source(raw):
    manifest=load_json(raw/'source_manifest.json')
    if manifest['version']!=COMMIT:raise WurError('source commit differs from pinned WUR version')
    root=raw/'snapshot'
    for entry in manifest['files']:
        path=(root/entry['path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():raise WurError(f'missing/unsafe pinned source {path}')
        if path.stat().st_size!=entry['bytes'] or sha256(path)!=entry['sha256']:raise WurError(f'source integrity mismatch: {path}')
    return manifest


def build_derivative(raw=RAW,output=DEFAULT_OUTPUT,preview_count=30,near_distance=6):
    raw,output=Path(raw).resolve(),Path(output).resolve()
    if output.exists():raise WurError(f'refusing existing derivative output: {output}')
    if not output.is_relative_to(HARVEST/'datasets/normalized'):raise WurError('output must remain under harvest_ai/datasets/normalized')
    source_manifest=verify_source(raw);source_root=raw/'snapshot';doc_path=source_root/'annotations.json'
    doc=load_json(doc_path);image_index,categories=audit_document(doc);byimage=defaultdict(list)
    for ann in doc['annotations']:byimage[ann['image_id']].append(ann)
    records=[];repairs=[];quarantine=[];image_hash_records=[]
    for n,(sid,im) in enumerate(image_index.items()):
        record={'source_image_id':sid,'file_name':im['file_name'],'width':im['width'],'height':im['height'],
                'source_image_path':str(source_root/'images'/im['file_name']),'annotations':[], 'errors':[], 'review_status':'UNKNOWN'}
        path=Path(record['source_image_path'])
        try:
            with Image.open(path) as original:
                record['exif_orientation']=original.getexif().get(274,1)
                image=ImageOps.exif_transpose(original).convert('RGB');image.load()
            if image.size!=(im['width'],im['height']):raise WurError(f'oriented image size {image.size} != COCO {(im["width"],im["height"])}')
            record.update(sha256=sha256(path),pixel_sha256=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest(),phash=phash64(image),readable=True)
            image_hash_records.append({k:record[k] for k in ('source_image_id','file_name','sha256','pixel_sha256','phash')})
        except (OSError,WurError) as exc:record.update(readable=False);record['errors'].append(str(exc))
        for ann in byimage[sid]:
            name=categories[ann['category_id']]['name']
            try:
                if ann.get('iscrowd',0):raise WurError('iscrowd cannot be silently converted to YOLO instance labels')
                box,repair=clip_bbox(ann.get('bbox'),im['width'],im['height'])
                points=ann.get('keypoints',[]) if name in KEYPOINTS else []
                if name in KEYPOINTS:validate_keypoints(points,im['width'],im['height'])
                item={'id':ann['id'],'source_category_id':ann['category_id'],'source_category':name,
                      'class_id':CATEGORIES.index(name),'class_name':DETECT_NAMES[CATEGORIES.index(name)],
                      'bbox':box,'source_bbox':ann['bbox'],'bbox_repair':repair,'keypoints':points,
                      'keypoint_names':KEYPOINTS.get(name,[]),'skeleton':categories[ann['category_id']].get('skeleton',[])}
                record['annotations'].append(item)
                if repair:repairs.append({'source_image_id':sid,'source_annotation_id':ann['id'],**repair})
            except WurError as exc:record['errors'].append(f'annotation {ann["id"]}: {exc}')
        if not byimage[sid]:record['errors'].append('no source annotation; coverage UNKNOWN, not a negative')
        record['format_eligible']=record.get('readable',False) and not record['errors']
        if record['errors']:quarantine.append({'sample_id':f'quarantine:image{sid}',**record})
        records.append(record)
        if (n+1)%150==0:print(f'Validated oriented WUR images: {n+1}/{len(image_index)}',flush=True)
    listed={x['file_name'] for x in doc['images']}
    for path in sorted((source_root/'images').iterdir()):
        if not path.is_file() or path.name in listed:continue
        entry={'sample_id':'quarantine:unlisted:'+path.name,'source_image_id':'unlisted:'+path.name,'file_name':path.name,
            'source_image_path':str(path),'annotations':[],'errors':['not in COCO image records; coverage UNKNOWN'],'review_status':'UNKNOWN','format_eligible':False}
        try:
            with Image.open(path) as original:image=ImageOps.exif_transpose(original).convert('RGB');image.load()
            entry.update(width=image.width,height=image.height,readable=True)
            image_hash_records.append({'source_image_id':entry['source_image_id'],'file_name':path.name,
                'sha256':sha256(path),'pixel_sha256':hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest(),'phash':phash64(image)})
        except OSError as exc:entry.update(readable=False);entry['errors'].append(str(exc))
        quarantine.append(entry)
    records_byid={r['source_image_id']:r for r in records}
    for entry in image_hash_records:
        entry['feature_counts']=dict(Counter(a['class_name'] for a in records_byid.get(entry['source_image_id'],{}).get('annotations',[])))
    groups,near_pairs=group_and_split(image_hash_records,near_distance)
    group_lookup={g['source_image_id']:g for g in groups}
    for rec in records:
        if rec['source_image_id'] in group_lookup:rec.update(group_lookup[rec['source_image_id']])
    duplicate_report={'phash_algorithm':'32x32 grayscale DCT, 8x8 low frequencies, median excluding DC; DC bit zero',
        'phash_hamming_threshold':near_distance,'near_duplicate_candidates':near_pairs,
        'scene_independence':'UNKNOWN','limitation':'pHash and filename families are conservative grouping proxies, not scene identity evidence.'}
    for field in ('sha256','pixel_sha256'):
        seen=defaultdict(list)
        for rec in image_hash_records:seen[rec[field]].append(rec['source_image_id'])
        duplicate_report[field+'_duplicate_groups']=[ids for ids in seen.values() if len(ids)>1]
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.wur-structural-',dir=output.parent))
    try:
        for source_name,target_name in (('LICENCE','SOURCE_LICENCE.txt'),('README.md','SOURCE_README.md')):
            if (source_root/source_name).is_file():shutil.copyfile(source_root/source_name,staging/target_name)
        (staging/'ATTRIBUTION.md').write_text(f'# Source attribution\n\nTomato Greenhouse Dataset, source repository akshaykburusa/tomato_greenhouse_dataset.\n\nPinned source: https://github.com/akshaykburusa/tomato_greenhouse_dataset/tree/{COMMIT}\n\nSource licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Original licence and README are preserved in SOURCE_LICENCE.txt and SOURCE_README.md.\n\nDerivative changes: name-based YOLO conversion, explicit visible-bbox clipping, separate six-point ROI tasks, crop/coverage quarantine, local previews, and provisional duplicate/sequence groups. No original ripeness/pedicel links have been added. See manifest, repairs, quarantine and split records for details. No source-author endorsement is implied.\n',encoding='utf-8')
        samples=[];crop_quarantine=[]
        for task in TASKS:
            for split in ('train','val','test'):
                (staging/task/'images'/split).mkdir(parents=True);(staging/task/'labels'/split).mkdir(parents=True)
            write_task_yaml(staging,output,task)
        for record in records:
            if not record['format_eligible']:continue
            sid=record['source_image_id'];split=record['split']
            with Image.open(record['source_image_path']) as original:image=ImageOps.exif_transpose(original).convert('RGB')
            suffix=Path(record['file_name']).suffix.lower() if record['exif_orientation']==1 else '.png'
            image_rel=f'detect/images/{split}/image_{sid}{suffix}';label_rel=f'detect/labels/{split}/image_{sid}.txt'
            if record['exif_orientation']==1:shutil.copyfile(record['source_image_path'],staging/image_rel)
            else:image.save(staging/image_rel)
            rows=[transform_annotation(ann,(0,0,image.width,image.height),ann['class_id']) for ann in record['annotations']]
            (staging/label_rel).write_text(label_text(rows),encoding='utf-8')
            samples.append(_sample('detect',f'detect:image{sid}',record,record['annotations'],image_rel,label_rel,staging,output,None))
            for task,spec in TASKS.items():
                if not spec['pose']:continue
                anns=[a for a in record['annotations'] if a['source_category']==spec['source_category']]
                for target in anns:
                    aid=target['id'];x,y,w,h=target['bbox'];xs=[x,x+w];ys=[y,y+h]
                    for px,py,v in zip(target['keypoints'][0::3],target['keypoints'][1::3],target['keypoints'][2::3]):
                        if v:xs.append(px);ys.append(py)
                    pad=max(4.,.1*max(max(xs)-min(xs),max(ys)-min(ys)))
                    crop=(max(0,math.floor(min(xs)-pad)),max(0,math.floor(min(ys)-pad)),min(image.width,math.ceil(max(xs)+pad)),min(image.height,math.ceil(max(ys)+pad)))
                    try:
                        included=crop_annotations(anns,crop)
                        if not included or not any(target['keypoints'][2::3]):raise WurError('target has no labelled keypoints')
                        rows=[transform_annotation(a,crop,0,pose=True) for a in included]
                        image_rel=f'{task}/images/{split}/ann_{aid}.png';label_rel=f'{task}/labels/{split}/ann_{aid}.txt'
                        image.crop(crop).save(staging/image_rel)
                        (staging/label_rel).write_text(label_text(rows),encoding='utf-8')
                        transformed=[]
                        for a in included:
                            item=dict(a);bx,by,bw,bh=a['bbox'];item['bbox']=[bx-crop[0],by-crop[1],bw,bh];pts=[]
                            for px,py,v in zip(a['keypoints'][0::3],a['keypoints'][1::3],a['keypoints'][2::3]):pts.extend([px-crop[0],py-crop[1],v] if v else [0,0,0])
                            item['keypoints']=pts;transformed.append(item)
                        samples.append(_sample(task,f'{task}:ann{aid}',record,transformed,image_rel,label_rel,staging,output,list(crop)))
                    except WurError as exc:crop_quarantine.append({'sample_id':f'{task}:ann{aid}','source_image_id':sid,'source_annotation_id':aid,'reason':str(exc),'crop_xyxy_px':crop})
        preview_dir=staging/'previews';preview_dir.mkdir();valid=[r for r in records if r['format_eligible']]
        ranked=sorted(valid,key=lambda r:-(sum(bool(a['keypoints']) for a in r['annotations'])*30+len(r['annotations'])))
        picked=[];family_counts=Counter()
        while ranked and len(picked)<preview_count:
            best=min(range(len(ranked)),key=lambda i:(family_counts[collection_family(ranked[i]['file_name'])],i))
            rec=ranked.pop(best);picked.append(rec);family_counts[collection_family(rec['file_name'])]+=1
        preview_index=[]
        for number,rec in enumerate(picked,1):
            name=f'{number:02d}_source_{rec["source_image_id"]}.jpg'
            with Image.open(rec['source_image_path']) as original:preview(ImageOps.exif_transpose(original),rec,preview_dir/name)
            preview_index.append({'file':'previews/'+name,'source_image_id':rec['source_image_id'],'source_filename':rec['file_name'],
                                  'source_annotation_ids':[a['id'] for a in rec['annotations']]})
        if preview_index:
            thumbs=[]
            for item in preview_index:
                with Image.open(staging/item['file']) as im:thumbs.append(ImageOps.pad(im,(320,240),color=(22,25,30)))
            sheet=Image.new('RGB',(320*5,240*math.ceil(len(thumbs)/5)),(22,25,30))
            for i,thumb in enumerate(thumbs):sheet.paste(thumb,((i%5)*320,(i//5)*240))
            sheet.save(preview_dir/'contact_sheet.jpg',quality=90)
        counts={task:dict(Counter(s['split'] for s in samples if s['task']==task)) for task in TASKS}
        manifest={'schema':'wur_structural_derivative_v1','source_commit':COMMIT,'source_coco_sha256':sha256(doc_path),
            'source_manifest_sha256':sha256(raw/'source_manifest.json'),'source_root':str(source_root),
            'taxonomy':{task:{**spec,**({'keypoint_names':KEYPOINTS[spec['source_category']],'skeleton':SKELETONS[spec['source_category']]} if spec['pose'] else {})} for task,spec in TASKS.items()},
            'scene_independence':'UNKNOWN','split_status':'PROVISIONAL_REQUIRES_MANUAL_SCENE_REVIEW','training_status':'NOT_READY',
            'benchmark_status':'NOT_READY','samples':samples,'sample_counts':counts,
            'review_required':'Per-sample annotation and coverage review plus independent scene-group evidence are required.',
            'bbox_clip_policy':'Visible bbox intersection; every repair records source and derivative coordinates. Raw COCO unchanged.',
            'crop_policy':'10% context, min4px; all fully contained same-class objects included; partial same-class overlaps quarantine crop.',
            'no_pedicel_or_ripeness_labels':True,'cut_readiness_allowed':False}
        write_json(staging/'manifest.json',manifest)
        write_json(staging/'source_records.json',records)
        write_json(staging/'bbox_repairs.json',repairs)
        write_json(staging/'quarantine.json',{'source_images':quarantine,'pose_crops':crop_quarantine})
        write_json(staging/'duplicates.json',duplicate_report)
        write_json(staging/'splits.json',{'assignments':groups,'scene_independence':'UNKNOWN','method':'conservative filename families + exact bytes/pixels + pHash candidate connected components; deterministic group assignment'})
        write_json(staging/'previews/index.json',preview_index)
        queue_samples=[{**s,'format_eligible':True,'review_status':'UNKNOWN'} for s in samples]
        for q in quarantine:
            if q.get('readable'):queue_samples.append({**q,'task':'quarantine','image_url':image_url(q['source_image_path']),
                'source_image_url':image_url(q['source_image_path']),'source_annotations':q['annotations'],'source_annotation_ids':[a['id'] for a in q['annotations']]})
        write_json(staging/'review_queue.json',{'schema':'wur_review_queue_v1','derivative_manifest_sha256':sha256(staging/'manifest.json'),
                   'derivative_root':str(output),'scene_independence':'UNKNOWN','samples':queue_samples})
        stats={'source_images':len(doc['images']),'source_annotations':len(doc['annotations']),
            'source_category_counts':dict(Counter(categories[a['category_id']]['name'] for a in doc['annotations'])),
            'valid_annotated_images':len(valid),'valid_annotations':sum(len(r['annotations']) for r in valid),
            'bbox_clipped_annotations':len(repairs),'quarantined_source_images':len(quarantine),
            'quarantined_unlisted_images':sum(str(q['source_image_id']).startswith('unlisted:') for q in quarantine),
            'quarantined_pose_rois':len(crop_quarantine),'pose_quarantine_reasons':dict(Counter(q['reason'].split(' object ')[0] for q in crop_quarantine)),
            'sample_counts':counts,'preview_count':len(preview_index),'phash_candidate_pairs':len(near_pairs),
            'exact_file_duplicate_groups':len(duplicate_report['sha256_duplicate_groups']),
            'exact_pixel_duplicate_groups':len(duplicate_report['pixel_sha256_duplicate_groups']),
            'connected_scene_proxy_groups':len({x['group_id'] for x in groups}),'scene_independence':'UNKNOWN','training_ready':False}
        write_json(staging/'processing_stats.json',stats)
        validation=validate_derivative(staging,check_hashes=True,expected_root=output)
        write_json(staging/'validation_report.json',validation)
        if validation['errors']:raise WurError(f'derivative verification failed: {validation["errors"][:5]}')
        staging.rename(output)
        return stats
    except Exception:
        # Retain failed staging for diagnosis; never replace a published derivative.
        print(f'Incomplete staging retained: {staging}',flush=True)
        raise


def _sample(task,sample_id,record,annotations,image_rel,label_rel,staging,output,crop):
    with Image.open(staging/image_rel) as im:width,height=im.size
    return {'sample_id':sample_id,'task':task,'source_image_id':record['source_image_id'],'source_filename':record['file_name'],
        'source_annotation_ids':[a['id'] for a in annotations],'source_image_sha256':record['sha256'],
        'source_image_url':image_url(record['source_image_path']),'source_annotations':record['annotations'],
        'source_width':record['width'],'source_height':record['height'],
        'group_id':record['group_id'],'split':record['split'],'crop_xyxy_px':crop,
        'image_relpath':image_rel,'label_relpath':label_rel,'width':width,'height':height,
        'image_sha256':sha256(staging/image_rel),'label_sha256':sha256(staging/label_rel),
        'annotations':annotations,'annotation_coverage':'UNKNOWN_PENDING_REVIEW',
        'image_url':image_url(output/image_rel),'review_status':'UNKNOWN'}


def _source_normalized_annotations(raw_annotations,image,categories):
    normalized=[]
    for ann in raw_annotations:
        name=categories[ann['category_id']]['name'];box,repair=clip_bbox(ann['bbox'],image['width'],image['height'])
        if ann.get('iscrowd',0):raise WurError('crowd annotation cannot be an ordinary YOLO row')
        points=ann.get('keypoints',[]) if name in KEYPOINTS else []
        if name in KEYPOINTS:validate_keypoints(points,image['width'],image['height'])
        normalized.append({'id':ann['id'],'source_category_id':ann['category_id'],'source_category':name,
            'class_id':CATEGORIES.index(name),'class_name':DETECT_NAMES[CATEGORIES.index(name)],'bbox':box,
            'source_bbox':ann['bbox'],'bbox_repair':repair,'keypoints':points,'keypoint_names':KEYPOINTS.get(name,[]),
            'skeleton':categories[ann['category_id']].get('skeleton',[])})
    return normalized


def _check_annotation_metadata(actual,expected):
    if len(actual)!=len(expected):raise WurError('annotation metadata count differs from source')
    for a,b in zip(actual,expected):
        for key in ('id','source_category_id','source_category','class_id','class_name','source_bbox','bbox_repair','keypoint_names','skeleton'):
            if a.get(key)!=b.get(key):raise WurError(f'annotation {b["id"]}: displayed {key} differs from source')
        for key in ('bbox','keypoints'):
            if len(a.get(key,[]))!=len(b[key]) or not np.allclose(a[key],b[key],rtol=0,atol=1e-8):raise WurError(f'annotation {b["id"]}: displayed {key} differs from source/crop')


def validate_derivative(root,check_hashes=True,expected_root=None):
    root=Path(root).resolve();final_root=Path(expected_root).resolve() if expected_root else root
    manifest=load_json(root/'manifest.json');errors=[];counts=Counter();seen=set();groups={};source_splits={};source_hash_splits={}
    if manifest.get('schema')!='wur_structural_derivative_v1':errors.append('unsupported derivative manifest')
    if manifest.get('source_commit')!=COMMIT:errors.append('source commit mismatch')
    try:
        source_root=Path(manifest['source_root']);source_path=source_root/'annotations.json'
        if sha256(source_path)!=manifest['source_coco_sha256']:raise WurError('pinned source COCO hash differs')
        source_doc=load_json(source_path);images,categories=audit_document(source_doc);byimage=defaultdict(list)
        for ann in source_doc['annotations']:byimage[ann['image_id']].append(ann)
        source_manifest_path=source_root.parent/'source_manifest.json'
        if sha256(source_manifest_path)!=manifest['source_manifest_sha256']:raise WurError('source provenance manifest changed')
        source_entries={e['path']:e for e in load_json(source_manifest_path)['files']}
    except (OSError,ValueError,KeyError) as exc:
        return {'format_valid':False,'errors':[f'source provenance: {exc}'],'sample_counts':{},'scene_independence':manifest.get('scene_independence','UNKNOWN'),'training_ready':False}
    expected_files=defaultdict(set)
    for task,spec in TASKS.items():
        try:
            config=yaml.safe_load((root/task/'data.yaml').read_text(encoding='utf-8'))
            if config.get('names')!=spec['names']:raise WurError('taxonomy mismatch')
            configured=Path(config.get('path',''))
            if not configured.is_absolute() or configured.resolve()!=(final_root/task).resolve():raise WurError('YAML path must point to this exact derivative/task')
            if any(config.get(split)!=f'images/{split}' for split in ('train','val','test')):raise WurError('YAML split paths differ from reviewed directories')
            allowed={'path','train','val','test','names'}|({'kpt_shape','flip_idx','kpt_names'} if spec['pose'] else set())
            if set(config)-allowed:raise WurError('unexpected YAML options may change dataset behavior')
            if manifest['taxonomy'][task]['names']!=spec['names']:raise WurError('manifest taxonomy differs')
            if spec['pose'] and (config.get('kpt_shape')!=[6,3] or config.get('kpt_names',{}).get(0)!=KEYPOINTS[spec['source_category']] or config.get('flip_idx')!=list(range(6))):raise WurError('keypoint semantics mismatch')
        except (OSError,ValueError,KeyError) as exc:errors.append(f'{task}: {exc}')
    normalized_cache={}
    for sample in manifest['samples']:
        sid=sample.get('sample_id','unknown');task=sample.get('task');spec=TASKS.get(task)
        if spec is None:errors.append(f'{sid}: unknown task');continue
        if sid in seen:errors.append(f'duplicate sample {sid}')
        seen.add(sid);counts[task]+=1
        split=sample.get('split')
        if split not in {'train','val','test'}:errors.append(f'{sid}: invalid split');continue
        for container,key in ((groups,sample['group_id']),(source_splits,str(sample['source_image_id'])),(source_hash_splits,sample['source_image_sha256'])):
            if key in container and container[key]!=split:errors.append(f'cross-split group/source/exact duplicate {sid}')
            container[key]=split
        paths={}
        for kind in ('image','label'):
            rel=Path(sample[kind+'_relpath']);expected_parent=Path(task)/('images' if kind=='image' else 'labels')/split
            path=(root/rel).resolve();paths[kind]=path
            if rel.parent!=expected_parent or not path.is_relative_to(root) or not path.is_file():errors.append(f'{sid}: missing/unsafe {kind} path');continue
            expected_files[expected_parent.as_posix()].add(path)
            if check_hashes and sha256(path)!=sample[kind+'_sha256']:errors.append(f'{sid}: changed {kind} hash')
        try:
            if paths['image'].stem!=paths['label'].stem or paths['label'].suffix!='.txt':raise WurError('image/label filename pairing differs')
            with Image.open(paths['image']) as im:
                im.load()
                if im.size!=(sample['width'],sample['height']):raise WurError('image dimensions changed')
            source_id=sample['source_image_id'];source_image=images[source_id]
            if sample['source_filename']!=source_image['file_name'] or (sample['source_width'],sample['source_height'])!=(source_image['width'],source_image['height']):raise WurError('source image metadata differs')
            if sample['source_image_sha256']!=source_entries['images/'+source_image['file_name']]['sha256']:raise WurError('source image hash is not publisher-pinned')
            if source_id not in normalized_cache:normalized_cache[source_id]=_source_normalized_annotations(byimage[source_id],source_image,categories)
            source_annotations=normalized_cache[source_id];_check_annotation_metadata(sample['source_annotations'],source_annotations)
            crop=sample.get('crop_xyxy_px')
            if spec['pose']:
                if not isinstance(crop,list) or len(crop)!=4 or any(type(x) is not int for x in crop):raise WurError('ROI must be four integer source pixel coordinates')
                l,t,r,b=crop
                if not (0<=l<r<=source_image['width'] and 0<=t<b<=source_image['height']):raise WurError('ROI outside source image')
                if (r-l,b-t)!=(sample['width'],sample['height']):raise WurError('ROI dimensions differ')
                same=[a for a in source_annotations if a['source_category']==spec['source_category']]
                expected_annotations=crop_annotations(same,crop)
                primary=int(sid.rsplit('ann',1)[1])
                if primary not in [a['id'] for a in expected_annotations]:raise WurError('ROI primary source annotation is missing')
            else:
                if crop is not None:raise WurError('Detect sample must use the complete oriented source image')
                crop=[0,0,source_image['width'],source_image['height']];expected_annotations=source_annotations
                if (sample['width'],sample['height'])!=(source_image['width'],source_image['height']):raise WurError('Detect sample dimensions differ from source')
            if sample['source_annotation_ids']!=[a['id'] for a in expected_annotations]:raise WurError('source annotation IDs/order or crop completeness differ')
            expected_rows=[transform_annotation(a,crop,0 if spec['pose'] else a['class_id'],pose=spec['pose']) for a in expected_annotations]
            displayed=[]
            for ann in expected_annotations:
                item=dict(ann);x,y,w,h=ann['bbox'];item['bbox']=[x-crop[0],y-crop[1],w,h]
                if spec['pose']:
                    points=[]
                    for x,y,v in zip(ann['keypoints'][0::3],ann['keypoints'][1::3],ann['keypoints'][2::3]):points.extend([x-crop[0],y-crop[1],v] if v else [0,0,0])
                    item['keypoints']=points
                displayed.append(item)
            _check_annotation_metadata(sample['annotations'],displayed)
            rows=[list(map(float,line.split())) for line in paths['label'].read_text().splitlines() if line.strip()]
            if not rows or len(rows)!=len(expected_rows):raise WurError('missing annotation rows')
            for row,expected in zip(rows,expected_rows):
                if len(row)!=len(expected) or any(not math.isfinite(n) for n in row) or not np.allclose(row,expected,rtol=0,atol=1e-8):raise WurError('YOLO class/bbox/keypoint row differs from pinned COCO and ROI transform')
        except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:errors.append(f'{sid}: {exc}')
    for task in TASKS:
        for split in ('train','val','test'):
            for kind in ('images','labels'):
                rel=f'{task}/{kind}/{split}';folder=root/rel
                actual={p.resolve() for p in folder.iterdir() if p.is_file()} if folder.is_dir() else set()
                if actual!=expected_files[rel]:errors.append(f'{rel}: directory membership differs from manifest (extra {len(actual-expected_files[rel])}, missing {len(expected_files[rel]-actual)})')
    ready=manifest.get('task_readiness',{})
    return {'format_valid':not errors,'errors':errors,'sample_counts':dict(counts),'group_cross_split_errors':sum('cross-split' in e for e in errors),
        'scene_independence':manifest.get('scene_independence','UNKNOWN'),'task_readiness':ready,
        'training_ready':bool(ready) and all(ready.get(task,{}).get('status')=='READY_FOR_TRAINING' for task in TASKS) and manifest.get('scene_independence')=='VERIFIED'}
