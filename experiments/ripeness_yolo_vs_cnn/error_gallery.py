"""Render traceable post-evaluation errors from frozen predictions; no model calls."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
from core import CLASSES, crop, read, rgb, write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=HERE/'runs/cnn_v1'
OUT=RUN/'evaluation_test/error_examples'


def main():
    OUT.mkdir(exist_ok=False)
    manifest=read(HERE/'data_v3/manifest.json')
    images={i['source_key']:i for i in manifest['images']}
    gt={g['object_id']:g for g in manifest['objects']}
    predictions={i['source_key']:i for i in read(RUN/'evaluation_test/predictions.json')}
    with (RUN/'evaluation_test/matched_pairs.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    predicates={
        'false_ripe_introduced':lambda p:int(p['gt'])!=0 and int(p['A'])!=0 and int(p['B'])==0,
        'false_ripe_fixed':lambda p:int(p['gt'])!=0 and int(p['A'])==0 and int(p['B'])!=0,
        'ripe_recall_lost':lambda p:int(p['gt'])==0 and int(p['A'])==0 and int(p['B'])!=0,
        'ripe_recall_gained':lambda p:int(p['gt'])==0 and int(p['A'])!=0 and int(p['B'])==0,
    }
    cases=[]
    for name,predicate in predicates.items():
        selected=next((p for p in rows if predicate(p)),None)
        if selected is None: continue
        info=images[selected['source_key']]
        im=rgb(ROOT/info['source_path'])
        det=next(d for d in predictions[selected['source_key']]['detections'] if d['detection_id']==int(selected['detection_id']))
        thumb=ImageOps.contain(im,(750,850))
        canvas=Image.new('RGB',(1100,950),'white'); canvas.paste(thumb,(0,60))
        draw=ImageDraw.Draw(canvas)
        draw.text((5,5),f'{name}: {selected["source_key"]}, detection #{selected["detection_id"]}, IoU={float(selected["iou"]):.3f}',fill='black')
        draw.text((5,23),'Cyan: YOLO box shared by A/B. Yellow: matched source GT box.',fill='black')
        scale=thumb.width/im.width
        for box,color in [(det['xyxy'],'cyan'),(gt[selected['gt_object_id']]['xyxy'],'yellow')]:
            draw.rectangle([box[0]*scale,box[1]*scale+60,box[2]*scale,box[3]*scale+60],outline=color,width=3)
        for index,(title,box) in enumerate([('Shared YOLO crop',det['xyxy']),('GT crop (diagnostic)',gt[selected['gt_object_id']]['xyxy'])]):
            canvas.paste(Image.fromarray(crop(im,box,280)),(800,65+index*360))
            draw.text((800,50+index*360),title,fill='black')
        label=f'GT: {CLASSES[int(selected["gt"])]}\nA: {CLASSES[int(selected["A"])]}\nB: {CLASSES[int(selected["B"])]}'
        draw.multiline_text((800,800),label,fill='black',spacing=6)
        canvas.save(OUT/f'{name}.jpg')
        cases.append(dict(selected,example=name,source_path=info['source_path'],source_sha256=info['source_sha256']))
    write(OUT/'cases.json',cases)
    print('Saved',len(cases),'post-evaluation examples, first occurrence per change type')


if __name__=='__main__': main()
