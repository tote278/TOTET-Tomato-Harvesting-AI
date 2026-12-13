"""Validation-only cached confirmation analysis. No training, detector or test reader."""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = 'runs/cnn_v1/'
VAL = OLD + 'evaluation_val/'
CLASSES = ('fully_ripe', 'partially_ripe', 'green', 'NEEDS_REOBSERVATION')
REOBS = 3
EXCLUDED = {'train:185', 'train:226', 'train:242', 'train:187'}
ALLOWED = {OLD+'locked.json', OLD+'yolo_val.json', VAL+'predictions.json',
           VAL+'matched_pairs.csv', VAL+'metrics.json', VAL+'missed_gt.json',
           'evidence/final_receipt.json', 'config.json', OLD+'best.pt',
           '../../runs/detect/cherry_yolo11n/weights/best.pt',
           '../../laboro_little/train/IMG_1160.jpg'}


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class ValidationReader:
    """Exact path allowlist, including no mixed-split manifest or source COCO."""
    def __init__(self, root=HERE):
        self.root=Path(root)
        self.access={}

    def get(self, relative):
        if relative not in ALLOWED:
            raise ValueError('Validation-only reader denied: '+str(relative))
        path=self.root/relative
        data=path.read_bytes()
        self.access[relative]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
        return data

    def json(self, relative):
        return json.loads(self.get(relative))


def load_validation(reader):
    locked=reader.json(OLD+'locked.json')
    seal=reader.json('evidence/final_receipt.json')['artifact_sha256']
    cfg=reader.json('config.json')
    cache=reader.json(OLD+'yolo_val.json')
    predictions=reader.json(VAL+'predictions.json')
    previous=reader.json(VAL+'metrics.json')
    missed=reader.json(VAL+'missed_gt.json')
    pairs=list(csv.DictReader(io.StringIO(reader.get(VAL+'matched_pairs.csv').decode('utf-8'))))
    for path in [OLD+'locked.json', OLD+'yolo_val.json', VAL+'predictions.json',VAL+'metrics.json',VAL+'missed_gt.json',VAL+'matched_pairs.csv']:
        if reader.access[path]['sha256']!=seal[path]:
            raise ValueError('Frozen input differs from original receipt: '+path)
    for path,key in [(OLD+'best.pt','cnn_sha256'),('../../runs/detect/cherry_yolo11n/weights/best.pt','yolo_sha256')]:
        reader.get(path)
        if reader.access[path]['sha256']!=locked[key]: raise ValueError('Model hash changed')
    if reader.access['config.json']['sha256']!=locked['config_sha256']:
        raise ValueError('Old config changed')
    if cache['split']!='val' or previous['split']!='val' or cache['inference']!=cfg['yolo']:
        raise ValueError('Wrong split/inference')
    if cache['manifest_sha256']!=locked['manifest_sha256'] or cache['yolo_sha256']!=locked['yolo_sha256']:
        raise ValueError('Cache provenance mismatch')
    if previous['cache_sha256']!=reader.access[OLD+'yolo_val.json']['sha256'] or previous['locked_sha256']!=reader.access[OLD+'locked.json']['sha256']:
        raise ValueError('Evaluation provenance mismatch')
    rows=validate_join(cache['images'],predictions,pairs)
    if len(rows)!=previous['detections'] or sum(r['gt'] is not None for r in rows)!=previous['matched_pairs']:
        raise ValueError('Counts differ')
    if len({r['source_key'] for r in rows})!=58 or previous['images']!=58:
        raise ValueError('Validation membership changed')
    if any(not g['source_key'].startswith('train:') or g['source_key'] in EXCLUDED for g in missed):
        raise ValueError('Forbidden missed GT source')
    return rows,previous,locked,missed


def validate_join(images,predictions,pairs):
    """Join by (source_key,detection_id), never by list position."""
    def index(entries):
        found={}; seen_images=set()
        for entry in entries:
            key=entry['source_key']
            if not key.startswith('train:') or key in EXCLUDED or key in seen_images:
                raise ValueError('Forbidden/duplicate source')
            seen_images.add(key)
            for det in entry['detections']:
                identity=(key,det['detection_id'])
                if identity in found: raise ValueError('Duplicate detection ID')
                found[identity]=(entry['source_sha256'],det)
        return found,seen_images
    original,sources=index(images); cnn,cnn_sources=index(predictions)
    if original.keys()!=cnn.keys() or sources!=cnn_sources: raise ValueError('Different boxes/images')
    matches={}; gt_ids=set()
    for p in pairs:
        key=(p['source_key'],int(p['detection_id']))
        if key not in original or key in matches or p['gt_object_id'] in gt_ids: raise ValueError('Invalid/nonunique pairing')
        a=original[key][1]; b=cnn[key][1]
        if json.loads(p['xyxy'])!=a['xyxy'] or int(p['A'])!=a['class_id'] or int(p['B'])!=b['cnn_class_id']:
            raise ValueError('Pair detection mismatch')
        if float(p['A_score'])!=a['score'] or not math.isclose(float(p['B_score']),max(b['cnn_probabilities']),abs_tol=1e-8):
            raise ValueError('Pair score mismatch')
        if not 0.5<=float(p['iou'])<=1 or int(p['gt']) not in range(3): raise ValueError('Invalid pair')
        if not p['gt_object_id'].startswith(p['source_key']+':'): raise ValueError('Wrong GT image')
        matches[key]=p; gt_ids.add(p['gt_object_id'])
    rows=[]
    for key,(source_sha,a) in original.items():
        cnn_sha,b=cnn[key]
        if source_sha!=cnn_sha or any(a[field]!=b[field] for field in ['detection_id','xyxy','class_id','score']):
            raise ValueError('A/C box or class/score changed')
        probs=b['cnn_probabilities']
        if len(probs)!=3 or any(not math.isfinite(x) or x<0 or x>1 for x in probs) or abs(sum(probs)-1)>1e-5:
            raise ValueError('Invalid CNN probabilities')
        if max(range(3),key=lambda j:probs[j])!=b['cnn_class_id']: raise ValueError('CNN argmax mismatch')
        p=matches.get(key)
        rows.append(dict(a,source_key=key[0],source_sha256=source_sha,cnn_class_id=b['cnn_class_id'],
                         cnn_ripe_probability=probs[0],gt=int(p['gt']) if p else None,
                         gt_object_id=p['gt_object_id'] if p else None,iou=float(p['iou']) if p else None))
    return rows


def decisions(rows,method,threshold=0.):
    if method not in ['A','B','C'] or not math.isfinite(threshold) or threshold<0:
        raise ValueError('Invalid gate')
    output=[]
    for r in rows:
        label=r['class_id']
        if label not in range(3): raise ValueError('Invalid class')
        if label==0:
            accepted=(method=='A' or (method=='B' and r['score']>=threshold) or
                      (method=='C' and r['cnn_class_id']==0 and r['cnn_ripe_probability']>=threshold))
            label=0 if accepted else REOBS
        output.append(label)
    return output


def score(rows,method,threshold=0.,missed_ripe=0):
    output=decisions(rows,method,threshold)
    ripe=sum(r['gt']==0 for r in rows)
    nonripe=sum(r['gt'] in (1,2) for r in rows)
    tp=sum(r['gt']==0 and p==0 for r,p in zip(rows,output))
    fp=sum(r['gt'] in (1,2) and p==0 for r,p in zip(rows,output))
    rejected=sum(p==REOBS for p in output)
    matched=sum(r['gt'] is not None for r in rows)
    errors=sum(r['gt'] is not None and p!=REOBS and p!=r['gt'] for r,p in zip(rows,output))
    accepted_matched=sum(r['gt'] is not None and p!=REOBS for r,p in zip(rows,output))
    return {'method':method,'threshold':threshold,'confirmed_true_ripe':tp,'ripe_denominator_matched':ripe,
            'ripe_recall_matched':tp/ripe if ripe else None,'ripe_denominator_all_gt':ripe+missed_ripe,
            'ripe_recall_all_gt':tp/(ripe+missed_ripe) if ripe+missed_ripe else None,
            'confirmed_nonripe':fp,'nonripe_denominator_matched':nonripe,'nonripe_confirmation_rate':fp/nonripe if nonripe else None,
            'needs_reobservation_all_boxes':rejected,
            'needs_reobservation_matched':sum(r['gt'] is not None and p==REOBS for r,p in zip(rows,output)),
            'needs_reobservation_true_ripe':sum(r['gt']==0 and p==REOBS for r,p in zip(rows,output)),
            'confirmed_ripe_unmatched':sum(r['gt'] is None and p==0 for r,p in zip(rows,output)),
            'boxes':len(rows),'matched_pairs':matched,'classification_coverage_all_boxes':(len(rows)-rejected)/len(rows),
            'classification_coverage_matched':accepted_matched/matched if matched else None,
            'accepted_matched_classification_errors':errors,'accepted_matched_denominator':accepted_matched,
            'accepted_matched_classification_error_rate':errors/accepted_matched if accepted_matched else None}


def thresholds(rows,method):
    values={.25 if method=='B' else 0., math.nextafter(1.,math.inf)}
    values.update(r['score'] if method=='B' else r['cnn_ripe_probability'] for r in rows
                  if r['class_id']==0 and (method=='B' or r['cnn_class_id']==0))
    return sorted(values)


def representative(points):
    return min(points,key=lambda p:(p['confirmed_nonripe'],p['confirmed_ripe_unmatched'],p['needs_reobservation_all_boxes'],p['threshold']))


def envelope(points):
    return {tp:representative([p for p in points if p['confirmed_true_ripe']==tp]) for tp in sorted({p['confirmed_true_ripe'] for p in points})}


def comparator(c,b_by_tp):
    tp=c['confirmed_true_ripe']
    if tp in b_by_tp:
        b=b_by_tp[tp]; delta=c['confirmed_nonripe']-b['confirmed_nonripe']
        return {'comparison':'exact','C':c,'B_exact':b,'delta_false_ripe_C_minus_B':delta,
                'verdict':'C_better' if delta<0 else ('B_better' if delta>0 else 'tie')}
    lower=[v for v in b_by_tp if v<tp]; upper=[v for v in b_by_tp if v>tp]
    return {'comparison':'bracket_only_not_equivalent','C':c,
            'B_lower_recall':b_by_tp[max(lower)] if lower else None,
            'B_higher_recall':b_by_tp[min(upper)] if upper else None,'verdict':'UNKNOWN_no_exact_recall'}


def analyze(rows,previous):
    missed_ripe=previous['missed_gt_by_class'].get('fully_ripe',0)
    a=score(rows,'A',missed_ripe=missed_ripe)
    b=[score(rows,'B',t,missed_ripe) for t in thresholds(rows,'B')]
    c=[score(rows,'C',t,missed_ripe) for t in thresholds(rows,'C')]
    be,ce=envelope(b),envelope(c)
    comparisons=[comparator(p,be) for p in ce.values()]
    eligible=[p for p in comparisons if p['C']['confirmed_true_ripe']>0 and p['verdict']=='C_better']
    anchor=comparator(c[0],be)
    selected=max(eligible,key=lambda p:p['C']['confirmed_true_ripe']) if eligible else anchor
    return {'A':a,'B_points':b,'C_points':c,'comparisons':comparisons,'primary_anchor':anchor,'selected':selected,
            'recommendation':'VALIDATION_CANDIDATE_ONLY' if eligible else 'KEEP_YOLO_ONLY',
            'nonzero_exact_counts':{v:sum(p['C']['confirmed_true_ripe']>0 and p['verdict']==v for p in comparisons) for v in ['C_better','tie','B_better','UNKNOWN_no_exact_recall']}}


def benchmark_decisions(rows,selected):
    configs=[('A',0.),('B',selected.get('B_exact',selected.get('B_lower_recall'))['threshold']),('C',selected['C']['threshold'])]
    result=[]
    for method,threshold in configs:
        for _ in range(20): decisions(rows,method,threshold)
        samples=[]
        for _ in range(100):
            start=time.perf_counter_ns()
            for _ in range(10): decisions(rows,method,threshold)
            samples.append((time.perf_counter_ns()-start)/1e6/10)
        result.append({'method':method,'threshold':threshold,'mean_ms_for_all_validation_boxes':statistics.mean(samples),
                       'median_ms_for_all_validation_boxes':statistics.median(samples),
                       'amortized_mean_ms_per_image':statistics.mean(samples)/58,
                       'note':'Python list gate only, cached scores in RAM, 100x10 repetitions; no crop/CNN/YOLO/decode'})
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    default=HERE/'runs/gates_val_v1'
    parser.add_argument('--output',type=Path,default=default)
    args=parser.parse_args(argv)
    out=args.output.resolve()
    if not out.is_relative_to((HERE/'runs').resolve()) or not out.name.startswith('gates_val_'):
        parser.error('Output must be a new runs/gates_val_* directory')
    if (out/'summary.json').exists() or (out/'analysis.log').exists():
        raise FileExistsError('Do not overwrite a previous gate run')
    out.mkdir(parents=True,exist_ok=True)
    protocol=(default/'protocol.json').read_bytes()
    if out!=default: (out/'protocol.json').write_bytes(protocol)
    reader=ValidationReader()
    try:
        rows,previous,locked,missed=load_validation(reader)
        result=analyze(rows,previous)
        cost=benchmark_decisions(rows,result['selected'])
        result['inherited_validation_cnn_latency']=previous['latency']
        result['decision_cost']=cost
        result['input_hashes']=dict(reader.access)
        result['protocol_sha256']=hashlib.sha256(protocol).hexdigest()
        from gate_outputs import export_tables,plot,demo,report
        configs=export_tables(out,rows,result)
        write(out/'rule_locked.json',{
            'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'status':result['recommendation'],'independent_validation':'UNKNOWN',
            'rules':{m:{'method':m,'threshold':p['threshold']} for m,p in configs.items()},
            'operator':'>=','nonripe_promotion':False,'rejection':'NEEDS_REOBSERVATION',
            'cnn_argmax_agreement_required':True,'detector_inference_unchanged':True,
            'cnn_sha256':locked['cnn_sha256'],'yolo_sha256':locked['yolo_sha256'],
            'validation_input_hashes':dict(reader.access),'protocol_sha256':result['protocol_sha256'],
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'confirmation_gates.py',HERE/'gate_outputs.py']},
            'PROTOCOL_PENDING':True,'READY_FOR_CUT':False,'execution_authorized':False})
        plot(out,result)
        demo(out,reader,rows,configs)
        report(out,result,previous,locked,cost,configs)
        write(out/'summary.json',result)
        write(out/'read_audit.json',{'policy':'Exact input allowlist; no mixed manifest or official-test content; source RGB limited to fixed validation demo',
                                  'data_model_inputs_opened':reader.access,'model_forwards':0,'training_steps':0,
                                  'official_test_files_opened':0,'v41_images_opened':0})
        # Rehash only the same approved inputs after execution, never enumerate test contents.
        initial=dict(reader.access)
        for path,item in initial.items():
            if hashlib.sha256(reader.get(path)).hexdigest()!=item['sha256']: raise ValueError('Input changed during run')
        text=json.dumps({'recommendation':result['recommendation'],'primary_anchor':result['primary_anchor'],
                         'selected':result['selected'],'counts':result['nonzero_exact_counts']},indent=2)
        (out/'analysis.log').write_text('PASS validation-only cached analysis\n'+text+'\n',encoding='utf-8')
        print(text)
        return 0
    except Exception:
        import traceback
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    raise SystemExit(main())
