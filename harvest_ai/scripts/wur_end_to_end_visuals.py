"""Offline E2E overlays and contact sheets using the existing WUR renderer."""
from __future__ import annotations
import csv
import html
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from wur_dataset import COLORS,_font,write_json
from wur_priority import overlay


def annotation(box,cls):
    x,y,r,b=box
    return {'class_id':cls,'bbox':[x,y,r-x,b-y]}


def prediction_overlay(image,prediction,config,region=None):
    origin=(0,0) if region is None else region['transform']['crop_xyxy_px'][:2]
    anns=[annotation(r['bbox_xyxy_source_px'],r['class_id']) for r in prediction['regions'] if r['transform']]
    size=image.size if region is None else (640,420)
    scale=min(size[0]/image.width,size[1]/image.height)
    left,top=(size[0]-round(image.width*scale))//2,(size[1]-round(image.height*scale))//2
    result=overlay(image,anns,size,origin=origin)
    if region is not None:
        canvas=Image.new('RGB',(size[0],size[1]+64),(23,27,34));canvas.paste(result,(0,64));result=canvas;top+=64
    draw=ImageDraw.Draw(result);font=_font(12)
    def point(xy):return (xy[0]-origin[0])*scale+left,(xy[1]-origin[1])*scale+top
    for item in prediction['regions'] if region is None else [region]:
        if not item['transform']:continue
        box=item['bbox_xyxy_source_px'];x,y=point(box[:2]);color=COLORS[item['class_id']]
        title=f'R{item["region_id"]} {item["class_name"]} D={item["detect_confidence"]:.2f} {item["status"]}'
        draw.text((4,30) if region is not None else (max(1,x),max(32,y-16)),title,fill=color,font=font,stroke_width=1,stroke_fill='black')
        selected=item['selected_index']
        indexes=range(len(item['candidates'])) if region is not None else ([] if selected is None else [selected])
        for index in indexes:
            candidate=item['candidates'][index];points=candidate['keypoints'];trusted=index==selected and item['status']=='SUCCESS'
            shade=color if trusted else '#aaaaaa'
            pbox=candidate['bbox_xyxy_source_px'];bx,by=point(pbox[:2]);br,bb=point(pbox[2:])
            draw.rectangle((bx,by,br,bb),outline=shade,width=1)
            draw.text((4,46) if region is not None and index==0 else (max(1,bx),max(64,by)),f'P{index} conf={candidate["confidence"]:.2f} anchorIoU={candidate["association_iou"]:.2f}',font=font,fill=shade,stroke_width=1,stroke_fill='black')
            for a,b in item['skeleton']:
                if a<=len(points) and b<=len(points) and points[a-1]['usable'] and points[b-1]['usable']:
                    draw.line((*point(points[a-1]['xy_source_px']),*point(points[b-1]['xy_source_px'])),fill=shade,width=2)
            for kp in points:
                px,py=point(kp['xy_source_px']);radius=3
                if not(0<=px<result.width and 0<=py<result.height):continue
                draw.ellipse((px-radius,py-radius,px+radius,py+radius),outline='white',fill=shade if kp['usable'] else None)
                draw.text((px+3,py+3),f'{kp["index"]+1}:{kp["name"]} p={kp["confidence"]:.2f}',font=font,fill=shade,stroke_width=1,stroke_fill='black')
    draw.rectangle((0,0,result.width,28),fill='black')
    draw.text((4,6),'PROVISIONAL | predicted ROI | scene UNKNOWN | no cutting authorization',font=_font(12),fill='yellow')
    return result


def save_image_artifacts(image,prediction,output,stem,config):
    images=output/'overlays';images.mkdir(exist_ok=True)
    rois=output/'rois'/stem;rois.mkdir(parents=True,exist_ok=True)
    path=images/(stem+'.jpg');prediction_overlay(image,prediction,config).save(path,quality=92)
    prediction['overlay_path']=path.relative_to(output).as_posix()
    for region in prediction['regions']:
        if not region['transform']:continue
        crop=image.crop(region['transform']['crop_xyxy_px']);name=f'R{region["region_id"]}-{region["class_name"]}'
        crop_path=rois/(name+'.png');crop.save(crop_path)
        overlay_path=rois/(name+'-overlay.jpg');prediction_overlay(crop,prediction,config,region).save(overlay_path,quality=93)
        region.update(roi_image_path=crop_path.relative_to(output).as_posix(),roi_overlay_path=overlay_path.relative_to(output).as_posix())
    return prediction


def write_csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def export_tables(output,records,model_bundle):
    image_rows=[];point_rows=[]
    for record in records:
        prediction=record['prediction'];common={'source_image':record['source_image'],'source_image_id':record.get('source_image_id'),
            'source_sha256':record['source_sha256'],'image_status':prediction['status'],
            'model_bundle_sha256':model_bundle,'metrics_status':'PROVISIONAL'}
        image_rows.append(dict(common,structural_rois=len(prediction['regions']),overlay_path=prediction['overlay_path']))
        if not prediction['regions']:point_rows.append(dict(common,status='UNKNOWN',reason='NO_STRUCTURAL_ROI'));continue
        for region in prediction['regions']:
            base=dict(common,region_id=region['region_id'],class_name=region['class_name'],status=region['status'],reason=region['reason'],
                detect_confidence=region['detect_confidence'],detect_bbox_xyxy=json.dumps(region['bbox_xyxy_source_px']),
                pose_task=region['pose_task'],crop_transform=json.dumps(region['transform']))
            if not region['candidates']:point_rows.append(base);continue
            for index,candidate in enumerate(region['candidates']):
                for point in candidate['keypoints']:
                    point_rows.append(dict(base,candidate_index=index,selected=index==region['selected_index'],
                        pose_confidence=candidate['confidence'],association_iou=candidate['association_iou'],
                        pose_bbox_xyxy=json.dumps(candidate['bbox_xyxy_source_px']),keypoint_name=point['name'],
                        keypoint_index=point['index'],keypoint_confidence=point['confidence'],usable=point['usable'],
                        xy_roi_px=json.dumps(point['xy_roi_px']),xy_source_px=json.dumps(point['xy_source_px'])))
    write_csv(output/'images.csv',image_rows,['source_image','source_image_id','source_sha256','image_status','structural_rois','overlay_path','model_bundle_sha256','metrics_status'])
    write_csv(output/'keypoints.csv',point_rows,['source_image','source_image_id','source_sha256','image_status','model_bundle_sha256','metrics_status',
        'region_id','class_name','status','reason','detect_confidence','detect_bbox_xyxy','pose_task','crop_transform',
        'candidate_index','selected','pose_confidence','association_iou','pose_bbox_xyxy','keypoint_name','keypoint_index',
        'keypoint_confidence','usable','xy_roi_px','xy_source_px'])


def contact_sheets(output,records):
    links=[]
    for offset in range(0,len(records),12):
        count=min(12,len(records)-offset);page=Image.new('RGB',(1200,((count+2)//3)*250),(25,28,32));draw=ImageDraw.Draw(page)
        for cell,record in enumerate(records[offset:offset+12]):
            x,y=(cell%3)*400,(cell//3)*250;prediction=record['prediction']
            with Image.open(output/prediction['overlay_path']) as image:
                thumb=ImageOps.contain(image,(396,216));page.paste(thumb,(x,y))
            caption=f'{record.get("source_image_id",Path(record["source_image"]).name)} | {prediction["status"]} | ROIs {len(prediction["regions"])}'
            draw.text((x+3,y+220),caption,font=_font(12),fill='white')
        path=output/f'contact-sheet-{offset//12+1:03d}.jpg';page.save(path,quality=88);links.append(path.name)
    # Small stratified triage of observed ROI statuses, deterministic and no scoring feedback.
    selected=[]
    for status in ('SUCCESS','UNKNOWN','AMBIGUOUS'):
        for cls in ('peduncle','petiole'):
            selected.extend([(r,roi) for r in records for roi in r['prediction']['regions']
                if roi['status']==status and roi['class_name']==cls and roi.get('roi_overlay_path')][:4])
    for offset in range(0,len(selected),12):
        count=min(12,len(selected)-offset);page=Image.new('RGB',(1200,((count+2)//3)*330),(25,28,32));draw=ImageDraw.Draw(page)
        for cell,(record,roi) in enumerate(selected[offset:offset+12]):
            x,y=(cell%3)*400,(cell//3)*330
            with Image.open(output/roi['roi_overlay_path']) as image:page.paste(ImageOps.contain(image,(396,298)),(x,y))
            draw.text((x+3,y+300),f'{record.get("source_image_id")} R{roi["region_id"]} {roi["class_name"]} {roi["status"]}',font=_font(12),fill='white')
        path=output/f'roi-contact-sheet-{offset//12+1:03d}.jpg';page.save(path,quality=90);links.append(path.name)
    return links


def write_report(output,records,metadata,metrics=None):
    sheets=contact_sheets(output,records)
    lines=['# WUR Detect -> predicted ROI -> Pose','',
        '**PROVISIONAL / EXPERIMENTAL_UNREVIEWED. Scene independence UNKNOWN. No cutting authorization.**','',
        f'Images processed: {len(records)}. Scope: {metadata["evaluation_scope"]}.',
        f'Threshold origin: {metadata["threshold_origin"]}. No parameter selection from test results.',
        'Pose inputs are exclusively Detect-predicted boxes plus frozen context margin. GT is used only by the post-inference scorer.','',
        '## Checks','',
        '- PASS: inference/export completed with pinned models, separate six-keypoint schemas and stored coordinate transforms.',
        '- UNKNOWN: official benchmark qualification, field performance and real physical crossing identity.',
        '- GT ROI pose scores are a separate experiment; no GT ROI score is reused as end-to-end performance.','']
    if metrics:
        lines+=['## Predicted ROI diagnostic metrics','',
            '| Class | TP/FP/FN | Precision | Recall | ROI eligible | ROI -> Pose success | All-GT E2E success | Conditional mean kp error px | All-GT PCK |',
            '|---|---|---|---|---|---|---|---|---|']
        def fmt(v):return 'UNKNOWN' if v is None else f'{v:.4f}'
        for name,value in [('all',metrics['aggregate']),*metrics['per_class'].items()]:
            lines.append(f'| {name} | {value["tp"]}/{value["fp"]}/{value["fn"]} | {fmt(value["precision"])} | {fmt(value["recall"])} | {fmt(value["roi_eligibility_rate"])} | {fmt(value["detect_roi_to_pose_success_rate"])} | {fmt(value["end_to_end_success_rate_all_gt"])} | {fmt(value["mean_keypoint_error_px_conditional"])} | {fmt(value["pck_all_labelled"])} |')
        lines+=['','Conditional point errors include confident points on correctly matched partial UNKNOWN poses; ambiguous/unusable points are excluded. All-GT PCK keeps missed/unusable points in its denominator; strict ROI success requires all six points.',
            f'Detect misses with no Pose opportunity: {len(metrics["detect_misses_no_pose_opportunity"])}. See metrics.json for annotation IDs, per-keypoint errors, visibility, proxy groups and clutter slices.','']
        if metrics.get('metric_protocol')=='WUR_GT_VISIBILITY_MASK_V2':
            lines+=['## GT-visibility-masked structural evaluability (V2)','',
                'Legacy all-six success above is retained for comparison. STRUCTURAL_POSE_EVALUABLE uses only GT visibility1/2 of each matched instance; excluded v0 points receive no accuracy credit. This is confidence/association evaluability, not geometric correctness. READY_FOR_CUT is always FALSE.','',
                '| Class | Mask-confident / matched GT ROI | Structurally evaluable / GT labelled instances | All-required-points PCK geometry pass / GT |',
                '|---|---|---|---|']
            for name,value in [('all',metrics['aggregate']),*metrics['per_class'].items()]:
                lines.append(f'| {name} | {value["roi_pose_gt_mask_confident"]}/{value["matched_gt_mask_rois"]} | {value["structural_pose_evaluable_gt"]}/{value["ground_truth_pose_evaluable"]} | {value["structural_geometry_pass_gt"]}/{value["ground_truth_pose_evaluable"]} |')
            lines+=['']
        write_csv(output/'metrics_PROVISIONAL.csv',[dict(class_name=k,**v) for k,v in [('all',metrics['aggregate']),*metrics['per_class'].items()]],
            ['class_name',*metrics['aggregate'].keys()])
    lines+=['## Examples and inspection','']
    # Include every source in index; examples are observed outcomes, never hand-labelled evidence.
    for status in ('SUCCESS','PARTIAL','UNKNOWN','AMBIGUOUS'):
        examples=[r for r in records if r['prediction']['status']==status][:3]
        if not examples:lines.append(f'- {status}: no whole-image example in this run; inspect region statuses.');continue
        for record in examples:lines.append(f'- {status}: [{Path(record["source_image"]).name}]({record["prediction"]["overlay_path"]})')
    lines+=['','### ROI examples (model statuses, not reviewer approval)','']
    for status in ('SUCCESS','UNKNOWN','AMBIGUOUS'):
        examples=[(r,roi) for r in records for roi in r['prediction']['regions'] if roi['status']==status and roi.get('roi_overlay_path')][:3]
        if not examples:lines.append(f'- {status}: no ROI example observed.');continue
        for record,roi in examples:
            lines.append(f'- {status}: [{Path(record["source_image"]).name} / R{roi["region_id"]} {roi["class_name"]}]({roi["roi_overlay_path"]}) — {roi["reason"]}')
    lines+=['',*[f'- [Post-inference GT comparison: {Path(r["source_image"]).name}]({r["diagnostic_path"]})' for r in records if r.get('diagnostic_path')]]
    lines+=['',*[f'![PROVISIONAL contact sheet]({name})' for name in sheets]]
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    items=[]
    for record in records:
        p=record['prediction'];items.append(f'<p><a href="{html.escape(p["overlay_path"])}">{html.escape(Path(record["source_image"]).name)} — {p["status"]}</a></p>')
        for region in p['regions']:
            if region.get('roi_overlay_path'):items.append(f'<a href="{region["roi_overlay_path"]}">ROI {region["region_id"]} {region["class_name"]}: {region["status"]}</a> | ')
        if record.get('diagnostic_path'):items.append(f'<a href="{record["diagnostic_path"]}">GT diagnostic comparison (post-inference)</a>')
    (output/'index.html').write_text('<meta charset="utf-8"><title>WUR PROVISIONAL</title><h1>WUR PROVISIONAL — scene UNKNOWN</h1>'+''.join(items),encoding='utf-8')


def gt_diagnostics(output,records,metrics):
    """GT is drawn only after scoring; never cropped for Pose inference."""
    folder=output/'gt_diagnostics';folder.mkdir()
    for index,record in enumerate(records):
        source_id=record['source_image_id']
        missed={m['source_annotation_id'] for m in metrics['detect_misses_no_pose_opportunity'] if m['source_image_id']==source_id}
        failed={m['source_annotation_id'] for m in metrics['matches'] if m['source_image_id']==source_id and (m['status']!='SUCCESS' or m['association_ambiguous'])}
        gt=[ann for ann in record['ground_truth'] if ann['class_id'] in (2,3)]
        with Image.open(record['source_image']) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
        view=overlay(image,gt,image.size);draw=ImageDraw.Draw(view)
        for ann in gt:
            x,y,_,_=ann['bbox'];reason='DETECT MISS' if ann['id'] in missed else 'POSE/ASSOCIATION UNKNOWN' if ann['id'] in failed else 'GT reference'
            draw.text((x,max(30,y-14)),f'GT ann{ann["id"]}: {reason}',font=_font(12),fill='red' if ann['id'] in missed else 'white',stroke_width=1,stroke_fill='black')
        draw.rectangle((0,0,view.width,28),fill='black');draw.text((4,6),'GT DIAGNOSTIC ONLY — never model input',font=_font(12),fill='yellow')
        with Image.open(output/record['prediction']['overlay_path']) as predicted:
            pair=Image.new('RGB',(view.width*2,view.height));pair.paste(view,(0,0));pair.paste(predicted,(view.width,0))
        path=folder/f'{index:04d}-image-{source_id}.jpg';pair.save(path,quality=92)
        record['diagnostic_path']=path.relative_to(output).as_posix()
