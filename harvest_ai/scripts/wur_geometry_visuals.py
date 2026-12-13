"""Reviewer evidence cards using the existing WUR GT overlay and review UI."""
from __future__ import annotations
import html
import math
import os
from pathlib import Path
from urllib.parse import urlencode
from PIL import Image,ImageDraw,ImageOps
from wur_dataset import HARVEST,_font,load_json,write_json
from wur_priority import overlay
from wur_end_to_end_visuals import write_csv


def panel(image,ann,region,origin,size=(520,360),show_crop=False):
    view=overlay(image,[ann] if ann else [],size,origin=origin)
    draw=ImageDraw.Draw(view);scale=min(size[0]/image.width,size[1]/image.height)
    left,top=(size[0]-round(image.width*scale))//2,(size[1]-round(image.height*scale))//2
    def xy(point):return ((point[0]-origin[0])*scale+left,(point[1]-origin[1])*scale+top)
    def rect(box,color,width=2):draw.rectangle((*xy(box[:2]),*xy(box[2:])),outline=color,width=width)
    if region:
        rect(region['bbox_xyxy_source_px'],'#27e76c')
        if show_crop and region.get('transform'):rect(region['transform']['crop_xyxy_px'],'yellow')
        indexes=[region['selected_index']] if region.get('selected_index') is not None else list(range(len(region['candidates'])))
        for candidate_index in indexes:
            selected=region['candidates'][candidate_index]
            if region.get('selected_index') is None:
                rect(selected['bbox_xyxy_source_px'],'#aaaaaa',1)
                draw.text((5,5+candidate_index*15),f'UNSELECTED C{candidate_index} p={selected["confidence"]:.2f} anchorIoU={selected["association_iou"]:.3f}',font=_font(11),fill='#eeeeee',stroke_fill='black',stroke_width=1)
            for p in selected['keypoints']:
                px,py=xy(p['xy_source_px']);color='#ff55ee' if p['usable'] and region.get('selected_index') is not None else '#aaaaaa'
                if ann and ann['keypoints'][3*p['index']+2]:
                    gt=ann['keypoints'][3*p['index']:3*p['index']+2];gx,gy=xy(gt)
                    if 0<=gx<size[0] and 0<=gy<size[1] and 0<=px<size[0] and 0<=py<size[1]:
                        draw.line((gx,gy,px,py),fill='#ffee33',width=2)
                        draw.ellipse((gx-4,gy-4,gx+4,gy+4),outline='white',width=2)
                if not(0<=px<size[0] and 0<=py<size[1]):continue
                draw.line((px-4,py-4,px+4,py+4),fill=color,width=2);draw.line((px-4,py+4,px+4,py-4),fill=color,width=2)
                draw.text((max(1,min(px+5,size[0]-150)),max(1,min(py+7,size[1]-16))),
                    f'P{p["index"]+1}:{p["name"]} p={p["confidence"]:.2f}',fill=color,font=_font(11),stroke_fill='black',stroke_width=1)
    return view


def evidence_card(case,paired,output,image):
    card=Image.new('RGB',(1560,520),(22,26,33));draw=ImageDraw.Draw(card);font=_font(14)
    heading=f'{case["case_id"]} | {case["category"]} | group={case["group_id"]}'
    draw.text((7,5),heading,font=font,fill='white')
    draw.text((7,26),'GT: WUR colour/white circle | prediction: magenta X (grey=low confidence) | residual/crop: yellow | Detect box: green',font=_font(13),fill='#ffe97a')
    ann,region=case['gt_annotation'],case['region']
    draw.text((7,48),'Full oriented source: image/annotation IDs above',font=font,fill='white')
    card.paste(panel(image,ann,region,(0,0),show_crop=True),(0,70))
    if region and region.get('transform'):
        crop=region['transform']['crop_xyxy_px'];roi=image.crop(crop)
        card.paste(panel(roi,ann,region,tuple(crop[:2])),(520,70))
        draw.text((527,48),f'Actual {case["roi_mode"]} input crop {crop}',font=font,fill='white')
        path=output/'roi_views'/(case['case_id']+'.png');roi.save(path)
        case['roi_pixel_view']=path.relative_to(output).as_posix()
    else:
        draw.text((530,190),'NO POSE OPPORTUNITY: no matched Detect ROI',font=font,fill='#ff9999')
    if paired and paired.get('region') and paired['region'].get('transform'):
        other=paired['region'];crop=other['transform']['crop_xyxy_px'];roi=image.crop(crop)
        card.paste(panel(roi,ann,other,tuple(crop[:2])),(1040,70))
        draw.text((1047,48),f'Same annotation: {paired["roi_mode"]} control',font=font,fill='white')
    else:draw.text((1050,190),'No saved paired ROI for this GT annotation',font=font,fill='#cccccc')
    y=438
    for point in case['points']:
        if point['keypoint'] not in ('peduncle/Pd_end','petiole/Pd'):continue
        text=f'{point["keypoint"]}: visibility={point["gt_visibility"]}, conf={point["confidence"]}, error_px={point["error_px"]}, outside_crop={point["outside_crop"]}'
        draw.text((7,y),text,font=_font(13),fill='white');y+=19
    draw.text((7,480),'PROVISIONAL | evidence relative to provided GT; physical cause/annotation review UNKNOWN | READY_FOR_CUT=false',font=_font(14),fill='#ffda6b')
    draw.text((7,500),'No inference rerun; this card is not a new annotation or reviewer approval.',font=_font(12),fill='#cccccc')
    return card


def render_review_pack(cases,analyses,output,root):
    (output/'cards').mkdir();(output/'roi_views').mkdir()
    oracle={(c['source_image_id'],c['source_annotation_id']):c for c in analyses['baseline','gt_roi']['cases']}
    recommended=next(candidate for candidate,mode in analyses if candidate!='baseline') if len({c for c,m in analyses})>1 else 'baseline'
    predicted={(c['source_image_id'],c['source_annotation_id']):c for c in analyses[recommended,'expanded_roi']['cases']}
    files=[];images={}
    for number,case in enumerate(cases):
        source=case['source_image']
        if source not in images:
            with Image.open(source) as raw:images[source]=ImageOps.exif_transpose(raw).convert('RGB')
        key=case['source_image_id'],case['source_annotation_id']
        paired=predicted.get(key) if case['roi_mode']=='gt_roi' else oracle.get(key)
        card=evidence_card(case,paired,output,images[source]);name=f'cards/{number:03d}-{case["case_id"]}.jpg';card.save(output/name,quality=93)
        case['evidence_card']=name
        relative=Path(os.path.relpath(HARVEST/'scripts/annotation_review.html',output)).as_posix()
        case['existing_reviewer_link']=relative+'?'+urlencode({'wur':'1','geometry':'1','case':case['case_id'],
            'image_id':case['source_image_id'],'annotation_id':case['source_annotation_id'] if case['source_annotation_id'] is not None else 'none',
            'task':case['class_name']+'_pose','keypoint':'Pd_end' if case['class_name']=='peduncle' else 'Pd'})
        files.append(name)
    sheets=[]
    for start in range(0,len(cases),12):
        part=cases[start:start+12];sheet=Image.new('RGB',(1560,math.ceil(len(part)/3)*210),(22,26,33));draw=ImageDraw.Draw(sheet)
        for cell,case in enumerate(part):
            x,y=cell%3*520,cell//3*210
            with Image.open(output/case['evidence_card']) as card:sheet.paste(ImageOps.contain(card,(518,173)),(x,y))
            draw.text((x+3,y+176),f'{start+cell:03d} img{case["source_image_id"]} ann{case["source_annotation_id"]} {case["class_name"]}',font=_font(12),fill='white')
            draw.text((x+3,y+192),case['category'],font=_font(11),fill='#ffe07c')
        file=f'contact-sheet-{start//12+1:02d}.jpg';sheet.save(output/file,quality=91);sheets.append(file)
    write_json(output/'review_cases.json',{'schema':'wur_geometry_review_evidence_v1','split':'val',
        'review_status':'UNKNOWN','cases':cases,'contact_sheets':sheets,'READY_FOR_CUT':False})
    write_csv(output/'review_index.csv',cases,['case_id','candidate','roi_mode','source_image_id','source_annotation_id','class_name','category',
        'reason','worst_confident_error_px','source_image','evidence_card','roi_pixel_view','existing_reviewer_link','priority_reasons','annotation_review_status'])
    rows=[]
    for index,case in enumerate(cases):
        label=html.escape(case['case_id']);cat=case['category']
        rows.append(f'<article data-category="{cat}"><h3>{index:03d} {label}</h3><p>{cat} | {html.escape(str(case["priority_reasons"]))}</p>'+
            f'<a href="{case["evidence_card"]}"><img loading="lazy" src="{case["evidence_card"]}" width="100%"></a>'+
            f'<p><a href="{case["evidence_card"]}">Full-resolution evidence</a> | <a href="{case["existing_reviewer_link"]}">Existing annotation reviewer</a></p></article>')
    categories=sorted({c['category'] for c in cases})
    text='<meta charset="utf-8"><title>WUR geometry validation audit</title><style>body{background:#151a20;color:#eee;font:16px Arial;margin:24px}a{color:#75cdff}article{max-width:1560px;border-bottom:1px solid #666;margin:18px 0}select{font-size:18px}</style>'
    text+='<h1>Validation104 geometry evidence — PROVISIONAL</h1><p>No inference rerun. No annotation decisions made. Physical cause and reviewer approval remain UNKNOWN. READY_FOR_CUT=false.</p>'
    text+='<p>GT/prediction cards include canonical GT ROI control when available. Open the existing reviewer for manual decisions; export them there. Do not import audit suggestions as approvals.</p>'
    text+='<label>Filter <select onchange="document.querySelectorAll(\'article\').forEach(x=>x.hidden=this.value!==\'ALL\'&&x.dataset.category!==this.value)"><option>ALL</option>'+''.join(f'<option>{c}</option>' for c in categories)+'</select></label>'
    text+=''.join(rows)
    (output/'index.html').write_text(text,encoding='utf-8')
    (output/'REVIEW_GUIDE.md').write_text('# Reviewer evidence guide\n\nOpen index.html or contact sheets; use full-resolution cards for GT/prediction residuals and the actual crop. Every card has validation source image and annotation IDs, source path and frozen mode.\n\nClassifications are automatic observations relative to GT, not human-reviewed root causes. Inspect peduncle/Pd_end and petiole/Pd first. Record physical wrong-instance or annotation inconsistency only after checking the source and schema. Use the linked existing WUR reviewer and export real decisions there; audit files are not reviewer exports.\n\nGeometry pass uses the already frozen confidence/PCK, not a new threshold. Missing GT points are not drawn as correct predictions. GT ROI controls never enter the predicted-ROI pipeline. No training or inference was run to generate this pack. READY_FOR_CUT=false.\n',encoding='utf-8')
