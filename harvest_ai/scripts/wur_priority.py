"""Deterministic review suggestions and visual evidence; never reviewer decisions."""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import html
import json
import math
import random
import tempfile
import textwrap
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlencode
from PIL import Image,ImageDraw,ImageOps
from wur_dataset import (HARVEST,WORKSPACE,DEFAULT_OUTPUT,KEYPOINTS,SKELETONS,COLORS,WurError,
                         load_json,write_json,sha256,image_url,validate_derivative,_font)

DEFAULT_BUNDLE=HARVEST/'reviews/wur_priority_v1'
PANELS={'bbox_clipped':'Bbox clipping: explicit source/derivative comparison',
 'clutter':'Structural/fruit overlap and dense annotations',
 'keypoint_difficult':'Unlabelled/occluded points, ROI edge and small-image proxies',
 'phash_pairs':'pHash candidate pairs: not confirmed duplicates',
 'scene_representatives':'Representatives of scene PROXY groups',
 'source_roi_compare':'Source/ROI geometric correspondence',
 'seeded_random':'Seeded random audit independent of risk flags',
 'roi_partial_neighbour':'Ineligible ROI diagnostics: partial same-class neighbour'}


def pose_correspondence(sample):
    """Check the primary annotation in source and crop without semantic permutation."""
    primary=int(sample['sample_id'].rsplit('ann',1)[1]);crop=sample['crop_xyxy_px']
    source=next(a for a in sample['source_annotations'] if a['id']==primary)
    target=next(a for a in sample['annotations'] if a['id']==primary)
    category=source['source_category'];names=KEYPOINTS[category]
    if target['source_category']!=category or source['keypoint_names']!=names or target['keypoint_names']!=names:
        raise WurError(f'{sample["sample_id"]}: source/crop keypoint order differs')
    if source['skeleton']!=SKELETONS[category] or target['skeleton']!=SKELETONS[category]:raise WurError('source/crop skeleton differs')
    details=[];errors=[];width,height=crop[2]-crop[0],crop[3]-crop[1]
    for index,name in enumerate(names):
        sx,sy,sv=source['keypoints'][index*3:index*3+3];x,y,v=target['keypoints'][index*3:index*3+3]
        if v!=sv:raise WurError('source/crop visibility differs')
        if v:
            error=max(abs(sx-crop[0]-x),abs(sy-crop[1]-y));errors.append(error)
            edge=min(x,y,width-x,height-y);fraction=min(x/width,y/height,(width-x)/width,(height-y)/height)
        else:error=0;edge=fraction=None
        details.append({'index':index+1,'name':name,'visibility':int(v),
            'source_xy_px':[sx,sy] if v else None,'crop_xy_px':[x,y] if v else None,
            'edge_distance_px':edge,'edge_fraction':fraction})
    maximum=max(errors,default=0.)
    if maximum>1e-7:raise WurError('source/crop keypoint coordinates differ')
    return {'keypoint_names':names,'skeleton':SKELETONS[category],'points':details,'max_coordinate_error_px':maximum}


def complexity(annotations):
    counts=Counter(a['class_name'] for a in annotations);overlaps=0
    for i,a in enumerate(annotations):
        for b in annotations[:i]:
            if not ({a['class_name'],b['class_name']}&{'peduncle','petiole'}):continue
            if a['class_name']==b['class_name']:continue
            x,y,w,h=a['bbox'];xx,yy,ww,hh=b['bbox']
            if min(x+w,xx+ww)>max(x,xx) and min(y+h,yy+hh)>max(y,yy):overlaps+=1
    return {'class_counts':dict(counts),'structural_fruit_cross_class_bbox_intersections':overlaps,
            'structural_instances':counts['peduncle']+counts['petiole']}


def make_priority_index(queue,repairs,duplicates,seed=20261030,random_per_stratum=10):
    samples=sorted(queue['samples'],key=lambda s:s['sample_id']);entries={};clips=defaultdict(list);source_complexity={}
    for repair in repairs:clips[repair['source_image_id']].append(repair['source_annotation_id'])
    pair_rows=[];source_pairs=defaultdict(list)
    by_source=defaultdict(list)
    for sample in samples:by_source[sample['source_image_id']].append(sample)
    for pair in duplicates.get('near_duplicate_candidates',[]):
        a,b=pair['image_a'],pair['image_b'];pid='pair-'+hashlib.sha256('|'.join(sorted(map(str,(a,b)))).encode()).hexdigest()[:12]
        def endpoint(source_id):
            rows=by_source.get(source_id,[])
            return next((s['sample_id'] for s in rows if s['task']=='detect'),rows[0]['sample_id'] if rows else None)
        row={'pair_id':pid,**pair,'sample_a':endpoint(a),'sample_b':endpoint(b)};pair_rows.append(row)
        source_pairs[a].append(pid);source_pairs[b].append(pid)
    for s in samples:
        sid=s['sample_id'];source=s['source_image_id'];tags=[];reasons=[];score=0
        if source not in source_complexity:source_complexity[source]=complexity(s.get('source_annotations',s.get('annotations',[])))
        features=dict(source_complexity[source]);clipped=sorted(set(clips.get(source,[])))
        if clipped and s['task']=='detect':tags.append('bbox_clipped');score+=200+min(50,len(clipped));reasons.append(f'{len(clipped)} explicitly clipped source bbox(es)')
        if features['structural_instances']>=3 and features['class_counts'].get('tomato',0)>=5 and features['structural_fruit_cross_class_bbox_intersections']>=4:
            tags.append('clutter');score+=min(100,features['structural_fruit_cross_class_bbox_intersections']+features['structural_instances']*2);reasons.append('dense cross-class bbox overlap proxy; not confirmed annotation error')
        if source_pairs[source]:tags.append('phash_pair');score+=150;reasons.append('source participates in pHash candidate pair')
        if s['task'].endswith('_pose'):
            match=pose_correspondence(s);features['pose_correspondence']=match
            unknown=[p['name'] for p in match['points'] if p['visibility']==0]
            occluded=[p['name'] for p in match['points'] if p['visibility']==1]
            edge=[p['name'] for p in match['points'] if p['visibility'] and p['edge_fraction']<=.06]
            if unknown:tags.append('keypoint_unlabelled');score+=60;reasons.append('source visibility=0: '+', '.join(unknown))
            if occluded:tags.append('keypoint_occluded');score+=70;reasons.append('source visibility=1: '+', '.join(occluded))
            if edge:tags.append('keypoint_edge');score+=80;reasons.append('labelled points <=6% from crop edge: '+', '.join(edge))
            if min(s['width'],s['height'])<48:tags.append('small_roi');score+=40;reasons.append('ROI shorter side <48 source pixels; resolution proxy')
            tags.append('source_roi_compare');score+=5
            if len(s['annotations'])>1:tags.append('multiple_same_task_objects');score+=50;reasons.append('crop includes more than one same-task annotated object')
        if s.get('pose_task') and s['task']=='quarantine':tags.append('roi_partial_neighbour');score+=90;reasons.append('excluded ROI crosses partial same-class neighbour; diagnostic only')
        entries[sid]={'sample_id':sid,'task':s['task'],'source_image_id':source,'group_id':s.get('group_id','quarantine'),
            'split':s.get('split','none'),'score':score,'tags':tags,'reasons':reasons,'features':features,
            'clipped_annotation_ids':clipped if s['task']=='detect' else [],'pair_ids':source_pairs[source],
            'eligible':s.get('format_eligible',s['task']!='quarantine') is True}
    panels={name:[] for name in PANELS}
    for sid,e in entries.items():
        if 'bbox_clipped' in e['tags']:panels['bbox_clipped'].append(sid)
        if 'clutter' in e['tags'] and e['task']=='detect':panels['clutter'].append(sid)
        if set(e['tags'])&{'keypoint_unlabelled','keypoint_occluded','keypoint_edge','small_roi'}:panels['keypoint_difficult'].append(sid)
        if 'source_roi_compare' in e['tags']:panels['source_roi_compare'].append(sid)
        if 'roi_partial_neighbour' in e['tags']:panels['roi_partial_neighbour'].append(sid)
    panels['phash_pairs']=sorted({row[key] for row in pair_rows for key in ('sample_a','sample_b') if row[key]})
    strata=defaultdict(list);representatives=defaultdict(list)
    for s in samples:
        if not entries[s['sample_id']]['eligible']:continue
        strata[(s['task'],s['split'])].append(s['sample_id'])
        representatives[(s['task'],s.get('group_id','unknown'))].append(s)
    rng=random.Random(seed)
    for key,ids in sorted(strata.items()):panels['seeded_random'].extend(rng.sample(sorted(ids),min(random_per_stratum,len(ids))))
    for key,rows in sorted(representatives.items()):
        rows=sorted(rows,key=lambda s:(len(s['annotations']) if s['task']=='detect' else s['width']*s['height'],s['sample_id']))
        for i in sorted({0,len(rows)//2,len(rows)-1}):panels['scene_representatives'].append(rows[i]['sample_id'])
    for name in ('scene_representatives','seeded_random'):
        for sid in panels[name]:entries[sid]['tags'].append(name);entries[sid]['score']+=20 if name=='scene_representatives' else 10
    for name in panels:
        if name!='seeded_random':panels[name]=sorted(set(panels[name]),key=lambda sid:(-entries[sid]['score'],sid))
    config={'seed':seed,'random_per_task_split':random_per_stratum,'edge_fraction':.06,'small_roi_short_side_px':48,
        'clutter_min_structures':3,'clutter_min_tomatoes':5,'clutter_min_cross_class_intersections':4}
    result={'schema':'wur_review_priority_v1','derivative_manifest_sha256':queue['derivative_manifest_sha256'],
        'config':config,'entries':entries,'panels':panels,'pairs':pair_rows,'clip_annotation_count':len(repairs),
        'scene_independence':'UNKNOWN','benchmark_status':'UNKNOWN','training_ready':False,
        'meaning':'Scores are deterministic review suggestions, not model uncertainty, errors, coverage evidence, or reviewer decisions.'}
    result['priority_bundle_id']=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
    return result


def _path(url):return WORKSPACE/url.lstrip('/')


def add_quarantined_roi_samples(queue,dataset,staging,output):
    quarantine=load_json(dataset/'quarantine.json')['pose_crops'];records={r['source_image_id']:r for r in load_json(dataset/'source_records.json')}
    extras=[];(staging/'quarantine_crops').mkdir()
    for q in quarantine:
        record=records[q['source_image_id']];crop=q['crop_xyxy_px'];task=q['sample_id'].split(':')[0];category='6kp_'+task.removesuffix('_pose')
        anns=[];partial=[]
        for source in record['annotations']:
            if source['source_category']!=category:continue
            x,y,w,h=source['bbox'];l,t,r,b=crop
            if min(x+w,r)<=max(x,l) or min(y+h,b)<=max(y,t):continue
            item=copy.deepcopy(source);item['bbox']=[x-l,y-t,w,h]
            item['keypoints']=[value for px,py,v in zip(source['keypoints'][0::3],source['keypoints'][1::3],source['keypoints'][2::3]) for value in ([px-l,py-t,v] if v else [0,0,0])]
            if x<l or y<t or x+w>r or y+h>b:partial.append(source['id'])
            anns.append(item)
        file=f'quarantine_crops/{task}_ann{q["source_annotation_id"]}.png'
        with Image.open(record['source_image_path']) as original:ImageOps.exif_transpose(original).convert('RGB').crop(crop).save(staging/file)
        extras.append({'sample_id':'quarantine:roi:'+q['sample_id'],'task':'quarantine','pose_task':task,
            'source_image_id':record['source_image_id'],'source_filename':record['file_name'],'source_annotation_ids':[a['id'] for a in anns],
            'source_annotations':record['annotations'],'annotations':anns,'source_width':record['width'],'source_height':record['height'],
            'width':crop[2]-crop[0],'height':crop[3]-crop[1],'crop_xyxy_px':crop,'group_id':record['group_id'],'split':record['split'],
            'source_image_url':image_url(record['source_image_path']),'image_url':image_url(output/file),'review_status':'UNKNOWN',
            'format_eligible':False,'partial_annotation_ids':partial,'errors':[q['reason'],'Diagnostic overlay only; no YOLO labels or training eligibility.']})
    return extras


def overlay(image,annotations,size,origin=(0,0),roi=None):
    width,height=size;scale=min(width/image.width,height/image.height);photo=image.convert('RGB').resize((round(image.width*scale),round(image.height*scale)))
    result=Image.new('RGB',size,(23,27,34));left=(width-photo.width)//2;top=(height-photo.height)//2;result.paste(photo,(left,top));draw=ImageDraw.Draw(result)
    def xy(x,y):return ((x-origin[0])*scale+left,(y-origin[1])*scale+top)
    def rectangle(box,color,line=2):
        x,y,w,h=box;a,b=xy(x,y);c,d=xy(x+w,y+h);draw.rectangle((a,b,c,d),outline=color,width=line)
    for ann in annotations:
        color=COLORS[ann['class_id']];rectangle(ann['bbox'],color)
        if ann.get('bbox_repair'):rectangle(ann['source_bbox'],'#ff5f32',1)
        points=ann.get('keypoints',[])
        for a,b in ann.get('skeleton',[]):
            i,j=(a-1)*3,(b-1)*3
            if points[i+2] and points[j+2]:draw.line((*xy(points[i],points[i+1]),*xy(points[j],points[j+1])),fill=color,width=2)
        for i,(x,y,v) in enumerate(zip(points[0::3],points[1::3],points[2::3])):
            if not v:continue
            px,py=xy(x,y);draw.ellipse((px-3,py-3,px+3,py+3),fill=color if v==2 else None,outline='white')
            text=f'{i+1}:{ann["keypoint_names"][i]} v{v}';font=_font(11)
            tx=max(1,min(px+4,width-draw.textbbox((0,0),text,font=font)[2]-2));ty=max(1,min(py+3,height-13))
            draw.text((tx,ty),text,font=font,fill=color,stroke_fill='black',stroke_width=1)
    if roi:rectangle([roi[0],roi[1],roi[2]-roi[0],roi[3]-roi[1]],'#ffee44',3)
    return result


def comparison_card(sample,dataset,staging,output,case=None,peer=None):
    card=Image.new('RGB',(820,390),(23,27,34));draw=ImageDraw.Draw(card);font=_font(13)
    source=_path(sample['source_image_url']);annotations=sample.get('source_annotations',sample.get('annotations',[]))
    with Image.open(source) as original:image=ImageOps.exif_transpose(original).convert('RGB')
    caption=[]
    if peer:
        card.paste(overlay(image,[],(405,260)),(0,30))
        with Image.open(_path(peer['source_image_url'])) as original:other=ImageOps.exif_transpose(original).convert('RGB')
        card.paste(overlay(other,[],(405,260)),(415,30));caption=[f'Peer image {peer["source_image_id"]}: {peer.get("source_filename",peer.get("file_name"))}']
    elif case:
        target=next(a for a in annotations if a['id']==case['source_annotation_id']);card.paste(overlay(image,[target],(405,260)),(0,30))
        x,y,w,h=target['bbox'];pad=max(15,.08*max(w,h));crop=[max(0,math.floor(x-pad)),max(0,math.floor(y-pad)),min(image.width,math.ceil(x+w+pad)),min(image.height,math.ceil(y+h+pad))]
        card.paste(overlay(image.crop(crop),[target],(405,260),origin=crop[:2]),(415,30))
        caption=[f'Annotation {target["id"]}; orange=source bbox, class color=clipped bbox',f'Before {target["source_bbox"]} -> after {target["bbox"]}']
    elif sample.get('crop_xyxy_px'):
        selected=set(sample['source_annotation_ids']);source_anns=[a for a in annotations if a['id'] in selected]
        card.paste(overlay(image,source_anns,(405,260),roi=sample['crop_xyxy_px']),(0,30))
        crop_path=_path(sample['image_url'])
        if crop_path.is_relative_to(output):crop_path=staging/crop_path.relative_to(output)
        with Image.open(crop_path) as original:crop_image=original.convert('RGB')
        card.paste(overlay(crop_image,sample['annotations'],(405,260)),(415,30))
        primary=int(sample['sample_id'].rsplit('ann',1)[1]);ann=next(a for a in sample['annotations'] if a['id']==primary)
        caption=[f'Source ROI {sample["crop_xyxy_px"]}; crop {sample["width"]}x{sample["height"]}; '+('INELIGIBLE diagnostic' if not sample.get('format_eligible',True) else 'UNKNOWN review'),
                 'Order: '+', '.join(ann['keypoint_names'])+' | visibility: '+','.join(str(v) for v in ann['keypoints'][2::3])]
    else:card.paste(overlay(image,annotations,(820,260)),(0,30))
    header=f'{sample["sample_id"]} | source image {sample["source_image_id"]} | annotation IDs '+','.join(map(str,sample.get('source_annotation_ids',[])))
    draw.text((6,5),textwrap.shorten(header,width=115,placeholder=' ... (full IDs in CSV)'),font=font,fill='white')
    lines=caption+[str(source)]
    y=296
    for line in lines:
        for wrapped in textwrap.wrap(line,115):draw.text((6,y),wrapped,font=_font(11),fill='#e7e7e7');y+=15
    return card


def _representative_subset(ids,entries,maximum):
    if len(ids)<=maximum:return ids
    buckets=defaultdict(list)
    for sid in ids:buckets[(entries[sid]['task'],entries[sid]['group_id'])].append(sid)
    result=[]
    while len(result)<maximum:
        for key in sorted(buckets):
            if buckets[key]:result.append(buckets[key].pop(0))
            if len(result)==maximum:break
    return result


def panel_cases(priority,repairs,panel):
    ids=priority['panels'][panel]
    if panel=='bbox_clipped':return [(f'detect:image{case["source_image_id"]}',case,None) for case in repairs]
    if panel=='phash_pairs':return [(pair['sample_a'],None,pair) for pair in priority['pairs'] if pair['sample_a'] and pair['sample_b']]
    maximum=len(ids) if panel in {'seeded_random','scene_representatives'} else (32 if panel=='roi_partial_neighbour' else 64)
    return [(sid,None,None) for sid in _representative_subset(ids,priority['entries'],maximum)]


def write_case_index(folder,panel,cases,byid):
    with (folder/'case_index.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['case','sample_id','source_image_id','target_annotation_id','source_annotation_ids','peer_image_id','source_path','sheet','cell','review_url']);writer.writeheader()
        for n,(sid,case,pair) in enumerate(cases):
            sample=byid[sid]
            writer.writerow({'case':n+1,'sample_id':sid,'source_image_id':sample['source_image_id'],
                'target_annotation_id':case['source_annotation_id'] if case else (int(sid.rsplit('ann',1)[1]) if sample.get('crop_xyxy_px') else ''),
                'source_annotation_ids':','.join(map(str,sample.get('source_annotation_ids',[]))),
                'peer_image_id':pair['image_b'] if pair else '', 'source_path':str(_path(sample['source_image_url'])),
                'sheet':f'sheet_{n//6+1:03d}.jpg','cell':n%6+1,
                'review_url':'/harvest_ai/scripts/annotation_review.html?'+urlencode({'wur':1,'sample':sid,'panel':panel})})


def build_bundle(dataset=DEFAULT_OUTPUT,output=DEFAULT_BUNDLE,seed=20261030):
    dataset,output=Path(dataset).resolve(),Path(output).resolve()
    if output.exists():raise WurError(f'refusing existing review bundle: {output}')
    if not output.is_relative_to((HARVEST/'reviews').resolve()):raise WurError('review bundle must remain under harvest_ai/reviews')
    validation=validate_derivative(dataset)
    if validation['errors']:raise WurError('existing derivative failed read-only validation')
    before=sha256(dataset/'manifest.json');queue=load_json(dataset/'review_queue.json')
    if queue['derivative_manifest_sha256']!=before:raise WurError('queue manifest binding differs')
    repairs=load_json(dataset/'bbox_repairs.json');duplicates=load_json(dataset/'duplicates.json')
    output.parent.mkdir(parents=True,exist_ok=True);staging=Path(tempfile.mkdtemp(prefix='.wur-priority-',dir=output.parent))
    (staging/'ATTRIBUTION.md').write_text('Tomato Greenhouse Dataset, akshaykburusa/tomato_greenhouse_dataset, commit 23aaed91f04daf6871b145f25635e08ce9312710. Source CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Source repository: https://github.com/akshaykburusa/tomato_greenhouse_dataset . These derived contact sheets add overlays, explicit source/ROI comparisons and automatic review suggestions. They add no ground-truth labels or reviewer approvals and imply no source-author endorsement. See the unchanged source licence in ../../datasets/normalized/wur_structural/SOURCE_LICENCE.txt.\n',encoding='utf-8')
    extras=add_quarantined_roi_samples(queue,dataset,staging,output);queue['samples'].extend(extras)
    priority=make_priority_index(queue,repairs,duplicates,seed);priority['extra_samples']=extras
    byid={s['sample_id']:s for s in queue['samples']};sheet_index={};body=['<h1>WUR systematic review suggestions</h1><p>All suggestions UNKNOWN. No reviewer decisions generated. Scene independence UNKNOWN. Start serve_wur_review.py and open links over localhost.</p>']
    summary=[]
    for panel,title in PANELS.items():
        folder=staging/panel;folder.mkdir();ids=priority['panels'][panel];cases=panel_cases(priority,repairs,panel)
        write_case_index(folder,panel,cases,byid)
        pages=[]
        for offset in range(0,len(cases),6):
            group=cases[offset:offset+6];sheet=Image.new('RGB',(1640,390*math.ceil(len(group)/2)),(23,27,34))
            for n,(sid,case,pair) in enumerate(group):
                peer=byid[pair['sample_b']] if pair else None
                card=comparison_card(byid[sid],dataset,staging,output,case,peer)
                if pair:ImageDraw.Draw(card).text((425,278),f'pHash Hamming={pair["phash_distance"]}: UNCONFIRMED',font=_font(12),fill='yellow')
                sheet.paste(card,((n%2)*820,(n//2)*390))
            name=f'{panel}/sheet_{offset//6+1:03d}.jpg';sheet.save(staging/name,quality=90);pages.append(name)
        sheet_index[panel]={'candidate_samples':len(ids),'contact_cases':len(cases),'pages':pages}
        body.append(f'<h2>{html.escape(title)}</h2><p>Candidate samples {len(ids)}; rendered cases {len(cases)}.</p>')
        body.extend(f'<a href="{page}">Sheet {i+1}</a> ' for i,page in enumerate(pages));body.append(f'<p><a href="{panel}/index.csv">Full CSV index</a></p><ul>')
        with (folder/'index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['sample_id','source_image_id','source_annotation_ids','source_path','task','split','group_id','score','reasons','review_url']);writer.writeheader()
            for sid in ids:
                s=byid[sid];e=priority['entries'][sid];url='/harvest_ai/scripts/annotation_review.html?'+urlencode({'wur':1,'sample':sid,'panel':panel})
                row={'sample_id':sid,'source_image_id':s['source_image_id'],'source_annotation_ids':','.join(map(str,s.get('source_annotation_ids',[]))),
                    'source_path':str(_path(s['source_image_url'])),'task':s['task'],'split':s.get('split','none'),'group_id':e['group_id'],
                    'score':e['score'],'reasons':' | '.join(e['reasons']),'review_url':url};writer.writerow(row)
                body.append(f'<li><a href="{html.escape(url)}">Review {html.escape(sid)}</a> | source image {html.escape(str(s["source_image_id"]))} | <a href="{html.escape(s["source_image_url"])}">Source file</a></li>')
        body.append('</ul>')
        (folder/'report.md').write_text(f'# {title}\n\nCandidate samples: {len(ids)}. Contact cases: {len(cases)}.\n\nThese are deterministic suggestions, not confirmed errors or decisions. Full source paths and IDs are in index.csv.\n',encoding='utf-8')
        summary.append({'panel':panel,**sheet_index[panel]});print(f'{panel}: {len(ids)} candidates, {len(cases)} contact cases, {len(pages)} sheets',flush=True)
    priority['contact_sheets']=sheet_index
    write_json(staging/'priority.json',priority);write_json(staging/'summary.json',{'panels':summary,'seed':seed,
        'eligible_samples':sum(e['eligible'] for e in priority['entries'].values()),'diagnostic_only_samples':sum(not e['eligible'] for e in priority['entries'].values()),
        'reviewer_decisions_created':0,'derivative_manifest_sha256':before,'training_ready':False,'benchmark_status':'UNKNOWN'})
    (staging/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:15px system-ui;max-width:1200px;margin:2rem auto}a{margin-right:1em}li{margin:.3em 0}</style>'+''.join(body),encoding='utf-8')
    if sha256(dataset/'manifest.json')!=before:raise WurError('derivative manifest changed during suggestion generation')
    staging.rename(output)
    return load_json(output/'summary.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--output',type=Path,default=DEFAULT_BUNDLE);p.add_argument('--seed',type=int,default=20261030);a=p.parse_args()
    try:print(json.dumps(build_bundle(a.dataset,a.output,a.seed),indent=2))
    except (WurError,OSError) as exc:p.exit(1,str(exc)+'\n')
if __name__=='__main__':main()
