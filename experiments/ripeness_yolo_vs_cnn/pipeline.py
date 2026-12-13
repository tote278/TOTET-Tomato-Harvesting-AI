"""Reproducible laptop-only YOLO versus small CNN experiment; no YOLO training."""
import argparse
import collections
import contextlib
import csv
import datetime
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core import (CLASSES, SOURCE_CLASSES, assert_same_boxes, check_leakage, crop,
                  mapping, match_boxes, metrics, phash, pixel_sha, read, rgb, sha, write)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(HERE / 'runtime/ultralytics'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def csv_write(path, rows):
    path = Path(path)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def newdir(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def contact(items, destination, columns=6):
    canvas = Image.new('RGB', (columns*176, ((len(items)+columns-1)//columns)*142), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (arr, label) in enumerate(items):
        x, y = i % columns*176, i//columns*142
        canvas.paste(Image.fromarray(arr).resize((104, 104)), (x, y))
        draw.text((x+2, y+105), label, fill='black')
    canvas.save(destination)


def prepare(cfg, data):
    newdir(data)
    manifest_path = ROOT/cfg['dataset']/'manifest.json'
    old = read(manifest_path)
    if old['names'] != {str(i): n for i, n in enumerate(SOURCE_CLASSES)}:
        raise ValueError('Prepared dataset class map mismatch')
    source = ROOT/cfg['source']
    coco = {s: read(source/'annotations'/f'{s}.json') for s in ['train', 'test']}
    maps = {s: mapping(coco[s]['categories']) for s in coco}
    annotations = {}
    for s, obj in coco.items():
        grouped = collections.defaultdict(list)
        for ann in obj['annotations']:
            grouped[ann['image_id']].append(ann)
        annotations[s] = grouped
    v41_path = ROOT/'harvest_ai/v41/workspaces/real-research-20261108-01/catalog.json'
    v41 = read(v41_path)
    excluded_sha = {f['source']['sha256'] for f in v41['frames']}
    excluded_pixels = {pixel_sha(rgb(v41_path.parent/f['source']['path'])) for f in v41['frames']}
    images, objects, hashes, excluded = [], [], [], []
    arrays = {s: [] for s in ['train', 'val']}
    targets = {s: [] for s in arrays}
    previews = {s: collections.defaultdict(list) for s in arrays}
    for index, item in enumerate(old['images']):
        s, split = item['original_split'], item['split']
        key = f"{s}:{item['source_image_id']}"
        path = source/item['source']
        if sha(path) != item['source_sha256']:
            raise ValueError('Source SHA changed')
        im = rgb(path, (item['width'], item['height']))
        pixels = pixel_sha(im)
        if pixels != item['pixels_sha256']:
            raise ValueError('Source pixels changed')
        if pixels in excluded_pixels or item['source_sha256'] in excluded_sha:
            if split == 'test':
                raise ValueError('V4.1 overlaps official test: preserve membership and resolve exclusion explicitly')
            excluded.append(dict(item, reason='V4.1 research image excluded from CNN training/selection/metrics'))
            print('Excluded V4.1 source',key,item['source'],flush=True)
            continue
        source_record = next(x for x in coco[s]['images'] if x['id'] == item['source_image_id'])
        if (source_record['width'], source_record['height']) != im.size:
            raise ValueError('COCO oriented dimensions mismatch')
        if source_record['file_name'] != Path(item['source']).name:
            raise ValueError('Source identity mismatch')
        anns = annotations[s][item['source_image_id']]
        output = dict(item, source_key=key, source_path=path.relative_to(ROOT).as_posix(), annotation_sha256=sha(source/'annotations'/f'{s}.json'))
        images.append(output)
        hashes.append(phash(im))
        label_rows = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= im.width+1e-6 and y+h <= im.height+1e-6):
                raise ValueError('Invalid COCO box')
            label = maps[s][ann['category_id']]
            box = [x, y, x+w, y+h]
            row = {'object_id': f'{key}:{ann["id"]}', 'source_key': key, 'source_image_id': item['source_image_id'],
                   'annotation_id': ann['id'], 'source_path': output['source_path'], 'source_sha256': item['source_sha256'],
                   'annotation_sha256': output['annotation_sha256'], 'split': split, 'class_id': label,
                   'class_name': CLASSES[label], 'xyxy': box}
            objects.append(row)
            label_rows.append([label, (x+w/2)/im.width, (y+h/2)/im.height, w/im.width, h/im.height])
            if split in arrays:
                arr = crop(im, box, cfg['cnn']['size'])
                arrays[split].append(arr)
                targets[split].append(label)
                if len(previews[split][label]) < 6:
                    previews[split][label].append((arr, f'{CLASSES[label]}\n{key}:{ann["id"]}'))
        actual = np.loadtxt(ROOT/cfg['dataset']/item['label'], ndmin=2)
        if actual.shape != np.asarray(label_rows).shape or not np.allclose(actual, label_rows, atol=1e-8, rtol=0):
            raise ValueError('Prepared YOLO labels differ from source COCO')
        if index % 50 == 0:
            print(f'Prepare {index+1}/{len(old["images"])}', flush=True)
    check_leakage(images)
    expected_test = {f'test:{x["id"]}' for x in coco['test']['images']}
    assert {x['source_key'] for x in images if x['split']=='test'} == expected_test and len(expected_test)==73
    near = []
    for i, a in enumerate(images):
        for j in range(i+1, len(images)):
            b = images[j]
            distance = (hashes[i]^hashes[j]).bit_count()
            if a['split'] != b['split'] and distance <= cfg['phash_hamming_threshold']:
                near.append({'a': a['source_key'], 'b': b['source_key'], 'a_split': a['split'], 'b_split': b['split'], 'hamming': distance})
    for split in arrays:
        np.savez_compressed(data/f'{split}_crops.npz', x=np.stack(arrays[split]), y=np.array(targets[split]))
        contact([item for c in range(3) for item in previews[split][c]], data/f'{split}_preview.jpg')
    result = {'images': images, 'objects': objects, 'classes': CLASSES,
              'prepared_manifest_sha256': sha(manifest_path), 'config_sha256': sha(HERE/'config.json'),
              'official_test_ids': sorted(expected_test), 'v41_excluded_count': len(excluded_sha), 'excluded_source_images':excluded, 'v41_catalog_sha256': sha(v41_path)}
    write(data/'manifest.json', result)
    csv_write(data/'manifest.csv', objects)
    counts = {s: {'images': sum(i['split']==s for i in images), 'objects': dict(collections.Counter(o['class_name'] for o in objects if o['split']==s))} for s in ['train','val','test']}
    write(data/'audit.json', {'counts': counts, 'exact_cross_split_duplicates': 0, 'near_duplicate_candidates': near,
                             'phash_bits': 63, 'phash_threshold': cfg['phash_hamming_threshold'], 'scene_independence': 'UNKNOWN',
                             'test_proxy_group_overlap': len({i['group'] for i in images if i['split']=='test'} & {i['group'] for i in images if i['split']!='test'}),
                             'note': 'Perceptual hashes cannot establish different plants/sessions; filename groups are proxies only.'})
    print('Prepared', counts, 'Near candidates:', len(near), flush=True)


def torch_setup(cfg):
    import torch
    torch.set_num_threads(4)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return torch, torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def model_create(cfg):
    from torch import nn
    blocks, incoming = [], 3
    for outgoing in cfg['cnn']['channels']:
        blocks += [nn.Conv2d(incoming, outgoing, 3, padding=1), nn.BatchNorm2d(outgoing), nn.ReLU(), nn.MaxPool2d(2)]
        incoming = outgoing
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(incoming, 3))


def tensor(array, torch, device):
    return torch.from_numpy(np.ascontiguousarray(array)).permute(0,3,1,2).to(device).float()/255


def predict_cnn(model, array, cfg, torch, device):
    if len(array) == 0:
        return np.empty((0, 3), dtype=np.float32)
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(array), cfg['cnn']['batch']):
            output.append(model(tensor(array[start:start+cfg['cnn']['batch']], torch, device)).softmax(1).cpu().numpy())
    return np.concatenate(output)


def smoke(cfg, data):
    torch, device = torch_setup(cfg)
    model = model_create(cfg).to(device)
    batch = np.load(data/'train_crops.npz')['x'][:8]
    output = predict_cnn(model, batch, cfg, torch, device)
    assert output.shape == (8,3) and np.isfinite(output).all() and np.allclose(output.sum(1),1)
    # A single backward pass tests gradients; no optimizer step, no trained checkpoint.
    model.train()
    loss = model(tensor(batch,torch,device)).square().mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    write(data/'smoke.json', {'status':'PASS','device':str(device),'forward_batch':8,'backward_finite':True,'optimizer_steps':0})
    print('PASS: CNN forward/backward smoke, no optimizer step')


def train(cfg, data, run):
    if read(data/'smoke.json')['status'] != 'PASS' or read(data/'visual_review.json')['status'] != 'PASS':
        raise ValueError('Smoke and visual crop review required')
    review = read(data/'visual_review.json')
    for name, digest in review['artifact_sha256'].items():
        if sha(data/name) != digest:
            raise ValueError(f'Reviewed dataset artifact changed: {name}')
    newdir(run)
    write(run/'config.json', cfg)
    torch, device = torch_setup(cfg)
    train_np, val_np = np.load(data/'train_crops.npz'), np.load(data/'val_crops.npz')
    x, y, vx, vy = train_np['x'], train_np['y'], val_np['x'], val_np['y']
    model = model_create(cfg).to(device)
    counts = np.bincount(y, minlength=3)
    weights = len(y)/(3*counts)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['cnn']['lr'], weight_decay=cfg['cnn']['weight_decay'])
    history, best, stale = [], -1., 0
    for epoch in range(1, cfg['cnn']['epochs']+1):
        start_time = time.perf_counter()
        model.train()
        indices = np.random.permutation(len(x))
        total_loss = 0.
        for start in range(0,len(x),cfg['cnn']['batch']):
            ix = indices[start:start+cfg['cnn']['batch']]
            batch = tensor(x[ix],torch,device)
            flips = torch.rand(len(ix),device=device)<.5
            batch[flips] = batch[flips].flip(-1)
            target = torch.tensor(y[ix],device=device,dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch),target)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(ix)
        probabilities = predict_cnn(model,vx,cfg,torch,device)
        vm = metrics(vy.tolist(),probabilities.argmax(1).tolist())
        entry = {'epoch':epoch,'train_loss':total_loss/len(x),'val_macro_f1':vm['macro_f1'],
                 'val_false_ripe':vm['false_ripe_count'],'val_ripe_recall':vm['ripe_recall'],'seconds':time.perf_counter()-start_time}
        history.append(entry)
        csv_write(run/'history.csv',history)
        payload = {'state_dict':model.state_dict(),'epoch':epoch,'config':cfg,'manifest_sha256':sha(data/'manifest.json')}
        torch.save(dict(payload,optimizer=optimizer.state_dict()),run/'last.pt')
        if vm['macro_f1'] > best:
            best, stale = vm['macro_f1'], 0
            torch.save(payload,run/'best.pt')
            write(run/'best_validation.json',dict(vm,epoch=epoch))
        else:
            stale += 1
        print(entry, flush=True)
        if stale >= cfg['cnn']['patience']:
            break
    write(run/'training_complete.json',{'epochs':len(history),'best_val_macro_f1':best,'early_stopped':stale>=cfg['cnn']['patience'],
                                      'train_class_counts':counts.tolist(),'class_weights':weights.tolist(),
                                      'parameters':sum(p.numel() for p in model.parameters()),'selection':'val macro-F1 only; earliest tie',
                                      'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                                      'python':sys.version,'torch':torch.__version__,'numpy':np.__version__})
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history]); axes[0].set_title('Train weighted CE')
    axes[1].plot([r['epoch'] for r in history],[r['val_macro_f1'] for r in history]); axes[1].set_title('Validation macro-F1')
    fig.tight_layout(); fig.savefig(run/'learning_curves.png'); plt.close(fig)


def lock(cfg, data, run):
    if (run/'locked.json').exists():
        raise FileExistsError('Already locked')
    assert (run/'training_complete.json').is_file()
    write(run/'locked.json', {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'config_sha256':sha(HERE/'config.json'),'run_config_sha256':sha(run/'config.json'),
        'manifest_sha256':sha(data/'manifest.json'),'cnn_sha256':sha(run/'best.pt'),
        'yolo_sha256':sha(ROOT/cfg['yolo_weights']),'best_validation':read(run/'best_validation.json'),
        'selection':'Maximum validation GT crop macro-F1, no test selection; no rejection threshold',
        'source_sha256':{p.name:sha(p) for p in [HERE/'core.py',HERE/'pipeline.py']}})
    print('Locked before any experiment test inference')


def verify_lock(cfg, data, run):
    locked = read(run/'locked.json')
    for field, path in [('config_sha256',HERE/'config.json'),('run_config_sha256',run/'config.json'),('manifest_sha256',data/'manifest.json'),('cnn_sha256',run/'best.pt'),('yolo_sha256',ROOT/cfg['yolo_weights'])]:
        if sha(path) != locked[field]:
            raise ValueError(f'Locked artifact changed: {field}')
    return locked


def load_cnn(cfg, data, run):
    verify_lock(cfg,data,run)
    torch, device = torch_setup(cfg)
    checkpoint = torch.load(run/'best.pt',map_location=device,weights_only=True)
    if checkpoint['manifest_sha256'] != sha(data/'manifest.json') or checkpoint['config'] != cfg:
        raise ValueError('CNN checkpoint provenance mismatch')
    model = model_create(cfg).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, torch, device


def detector(cfg):
    from ultralytics import YOLO
    model = YOLO(str(ROOT/cfg['yolo_weights']),task='detect')
    if model.names != dict(enumerate(SOURCE_CLASSES)):
        raise ValueError('Wrong detector class map')
    return model


def detect(model, im, cfg):
    result = model.predict(source=im,device=0 if __import__('torch').cuda.is_available() else 'cpu',verbose=False,save=False,**cfg['yolo'])[0]
    return [{'detection_id':i,'xyxy':[float(v) for v in b],'class_id':int(c),'score':float(s)}
            for i,(b,c,s) in enumerate(zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),strict=True))]


def cache(cfg, data, run, split):
    locked = verify_lock(cfg,data,run)
    path = run/f'yolo_{split}.json'
    if path.exists():
        raise FileExistsError('Cache already exists; reuse it, never rerun YOLO for this split')
    manifest = read(data/'manifest.json')
    model = detector(cfg)
    images = []
    for item in manifest['images']:
        if item['split'] != split:
            continue
        source = ROOT/item['source_path']
        assert sha(source)==item['source_sha256']
        im = rgb(source,(item['width'],item['height']))
        images.append({'source_key':item['source_key'],'source_sha256':item['source_sha256'],'detections':detect(model,im,cfg)})
        print('YOLO cached',split,len(images),flush=True)
    import ultralytics
    write(path, {'split':split,'yolo_sha256':locked['yolo_sha256'],'manifest_sha256':locked['manifest_sha256'],
                 'inference':cfg['yolo'],'ultralytics':ultralytics.__version__,'images':images})


def synchronize(torch, device):
    if device.type=='cuda':
        torch.cuda.synchronize()


def plot_confusions(result, out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    for ax,name in zip(axes,['A','B','CNN_GT_diagnostic']):
        cm = np.array(result[name]['confusion_matrix_rows_gt_columns_prediction'])
        ax.imshow(cm,cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(cm[i,j]),ha='center',color='red')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,title=name,xlabel='Predicted',ylabel='GT')
        ax.tick_params(axis='x',rotation=35)
    fig.tight_layout(); fig.savefig(out/'confusion_matrices.png'); plt.close(fig)


def evaluate(cfg, data, run, split, output=None):
    model, torch, device = load_cnn(cfg,data,run)
    out = newdir(output or run/f'evaluation_{split}')
    manifest = read(data/'manifest.json')
    cache_path = run/f'yolo_{split}.json'
    saved = read(cache_path)
    if saved['manifest_sha256'] != sha(data/'manifest.json') or saved['yolo_sha256'] != sha(ROOT/cfg['yolo_weights']) or saved['inference'] != cfg['yolo'] or saved['split'] != split:
        raise ValueError('YOLO cache provenance mismatch')
    images = {i['source_key']:i for i in manifest['images'] if i['split']==split}
    if len(saved['images']) != len(images) or {i['source_key'] for i in saved['images']} != set(images):
        raise ValueError('YOLO cache membership differs')
    objects = collections.defaultdict(list)
    for o in manifest['objects']:
        objects[o['source_key']].append(o)
    pairs_out, unmatched, missed, all_predictions, timings, gt_truth, gt_pred = [], [], [], [], [], [], []
    # Warm CUDA kernels and transfer paths before measuring additional stage latency.
    for _ in range(5):
        predict_cnn(model,np.zeros((16,cfg['cnn']['size'],cfg['cnn']['size'],3),dtype=np.uint8),cfg,torch,device)
    error_items = []
    for entry in saved['images']:
        item = images[entry['source_key']]
        assert entry['source_sha256']==item['source_sha256']==sha(ROOT/item['source_path'])
        im = rgb(ROOT/item['source_path'],(item['width'],item['height']))
        detections = entry['detections']
        synchronize(torch,device); t0=time.perf_counter()
        crops = np.stack([crop(im,d['xyxy'],cfg['cnn']['size']) for d in detections]) if detections else np.empty((0,cfg['cnn']['size'],cfg['cnn']['size'],3),dtype=np.uint8)
        probabilities = predict_cnn(model,crops,cfg,torch,device)
        synchronize(torch,device); elapsed=(time.perf_counter()-t0)*1000
        b = [dict(d,cnn_class_id=int(p.argmax()),cnn_probabilities=p.tolist()) for d,p in zip(detections,probabilities,strict=True)]
        assert_same_boxes(detections,b)
        all_predictions.append(dict(entry,detections=b))
        timings.append({'source_key':item['source_key'],'detections':len(b),'crop_cnn_ms':elapsed})
        gt = objects[item['source_key']]
        matched = match_boxes([d['xyxy'] for d in detections],[g['xyxy'] for g in gt],cfg['match_iou'])
        for i,j,iou in matched:
            t,a,bp = gt[j]['class_id'],detections[i]['class_id'],b[i]['cnn_class_id']
            pairs_out.append({'source_key':item['source_key'],'detection_id':detections[i]['detection_id'],'gt_object_id':gt[j]['object_id'],
                              'iou':iou,'gt':t,'A':a,'B':bp,'A_score':detections[i]['score'],'B_score':max(b[i]['cnn_probabilities']),
                              'xyxy':detections[i]['xyxy'],'A_correct_B_wrong':a==t and bp!=t,'A_wrong_B_correct':a!=t and bp==t})
            if (a != t or bp != t) and len(error_items)<24:
                error_items.append((crops[i],f'GT:{CLASSES[t]}\nA:{CLASSES[a]} B:{CLASSES[bp]}\n{item["source_key"]} box{i}'))
        mi, mj = {p[0] for p in matched},{p[1] for p in matched}
        unmatched += [dict(source_key=item['source_key'],**d) for i,d in enumerate(b) if i not in mi]
        missed += [g for j,g in enumerate(gt) if j not in mj]
        gcrops = np.stack([crop(im,g['xyxy'],cfg['cnn']['size']) for g in gt])
        gp = predict_cnn(model,gcrops,cfg,torch,device).argmax(1)
        gt_truth += [g['class_id'] for g in gt]; gt_pred += gp.tolist()
        print('Evaluated',split,item['source_key'],len(matched),'pairs',flush=True)
    result = {'split':split,'classes':CLASSES,'matching':cfg['matching'],'match_iou':cfg['match_iou'],
              'A':metrics([p['gt'] for p in pairs_out],[p['A'] for p in pairs_out]),
              'B':metrics([p['gt'] for p in pairs_out],[p['B'] for p in pairs_out]),
              'CNN_GT_diagnostic':metrics(gt_truth,gt_pred),
              'paired_changes':{'A_correct_B_wrong':sum(p['A_correct_B_wrong'] for p in pairs_out),'A_wrong_B_correct':sum(p['A_wrong_B_correct'] for p in pairs_out),
                                'false_ripe_fixed':sum(p['gt']!=0 and p['A']==0 and p['B']!=0 for p in pairs_out),
                                'false_ripe_introduced':sum(p['gt']!=0 and p['A']!=0 and p['B']==0 for p in pairs_out)},
              'images':len(images),'detections':sum(len(i['detections']) for i in saved['images']), 'matched_pairs':len(pairs_out),
              'missed_gt':len(missed),'missed_gt_by_class':dict(collections.Counter(CLASSES[g['class_id']] for g in missed)),
              'unmatched_detections':len(unmatched),'unmatched_A_fully_ripe':sum(d['class_id']==0 for d in unmatched),
              'unmatched_B_fully_ripe':sum(d['cnn_class_id']==0 for d in unmatched),
              'same_boxes':True,'no_rejection':True,'coverage':1.,'benchmark_status':cfg['benchmark_status'],
              'latency':{'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'warmup_batches':5,
                         'definition':'synchronized wall time: crop+aspect resize+tensor+transfer+CNN+softmax+CPU probabilities; excludes image decode/YOLO/GT/scoring',
                         'per_image_mean_ms':float(np.mean([t['crop_cnn_ms'] for t in timings])),
                         'per_image_median_ms':float(np.median([t['crop_cnn_ms'] for t in timings])),
                         'per_image_p95_ms':float(np.percentile([t['crop_cnn_ms'] for t in timings],95)),
                         'amortized_per_detection_ms':sum(t['crop_cnn_ms'] for t in timings)/max(1,sum(t['detections'] for t in timings))},
              'cache_sha256':sha(cache_path),'locked_sha256':sha(run/'locked.json')}
    assert result['detections']==result['matched_pairs']+result['unmatched_detections']
    assert len(gt_truth)==result['matched_pairs']+result['missed_gt']
    write(out/'metrics.json',result)
    write(out/'predictions.json',all_predictions)
    write(out/'unmatched_detections.json',unmatched); write(out/'missed_gt.json',missed)
    csv_write(out/'matched_pairs.csv',pairs_out); csv_write(out/'latency.csv',timings)
    csv_write(out/'gt_crop_predictions.csv',[{'object_id':g['object_id'],'gt':g['class_id'],'CNN':p} for g,p in zip([g for e in saved['images'] for g in objects[e['source_key']]],gt_pred,strict=True)])
    if error_items:
        contact(error_items,out/'errors.jpg',columns=4)
    plot_confusions(result,out)
    print('RESULT',result,flush=True)


def demo(cfg,data,run,image_path,out):
    if out.exists():
        raise FileExistsError(out)
    model, torch, device = load_cnn(cfg,data,run)
    im = rgb(image_path)
    # Reuse any known split cache when this is an evaluation image.
    source_hash = sha(image_path)
    detections = None
    for split in ['val','test']:
        cp=run/f'yolo_{split}.json'
        if cp.exists():
            for row in read(cp)['images']:
                if row['source_sha256']==source_hash:
                    detections=row['detections']
    if detections is None:
        detections=detect(detector(cfg),im,cfg)
    arrays=np.stack([crop(im,d['xyxy'],cfg['cnn']['size']) for d in detections]) if detections else np.empty((0,96,96,3),dtype=np.uint8)
    probs=predict_cnn(model,arrays,cfg,torch,device)
    display=im.copy(); display.thumbnail((900,900))
    scale=display.width/im.width
    canvas=Image.new('RGB',(display.width*2,display.height+35),'white')
    canvas.paste(display,(0,35)); canvas.paste(display,(display.width,35))
    draw=ImageDraw.Draw(canvas)
    draw.text((5,8),'A: YOLO laptop (same boxes)',fill='black')
    draw.text((display.width+5,8),'B: YOLO + small CNN (same boxes)',fill='black')
    records=[]
    for d,p in zip(detections,probs,strict=True):
        box=[v*scale for v in d['xyxy']]
        for panel,cls in enumerate([d['class_id'],int(p.argmax())]):
            offset=panel*display.width
            shifted=[box[0]+offset,box[1]+35,box[2]+offset,box[3]+35]
            draw.rectangle(shifted,outline=['red','orange','lime'][cls],width=2)
            label=f'#{d["detection_id"]} {CLASSES[cls]}'
            bounds=draw.textbbox((shifted[0],shifted[1]),label)
            draw.rectangle(bounds,fill='black'); draw.text((shifted[0],shifted[1]),label,fill='white')
        records.append(dict(d,cnn_class_id=int(p.argmax()),cnn_probabilities=p.tolist()))
    assert_same_boxes(detections,records)
    out.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(out)
    write(out.with_suffix('.json'),{'source':str(image_path),'source_sha256':source_hash,'detections':records,'same_boxes':True})
    print('Demo saved:',out)


class Tee:
    def __init__(self, stream, log): self.stream,self.log=stream,log
    def write(self,text): self.stream.write(text); self.log.write(text); self.log.flush()
    def flush(self): self.stream.flush(); self.log.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','smoke','train','lock','cache','eval','demo'])
    parser.add_argument('--data',type=Path,default=HERE/'data_v3')
    parser.add_argument('--run',type=Path,default=HERE/'runs/cnn_v1')
    parser.add_argument('--split',choices=['val','test'],default='val')
    parser.add_argument('--image',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    cfg=read(HERE/'config.json')
    logs=HERE/'logs'; logs.mkdir(exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    with (logs/f'{stamp}-{args.command}.log').open('x',encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            try:
                print('COMMAND',vars(args),'UTC',stamp,flush=True)
                if args.command=='prepare': prepare(cfg,args.data)
                elif args.command=='smoke': smoke(cfg,args.data)
                elif args.command=='train': train(cfg,args.data,args.run)
                elif args.command=='lock': lock(cfg,args.data,args.run)
                elif args.command=='cache': cache(cfg,args.data,args.run,args.split)
                elif args.command=='eval': evaluate(cfg,args.data,args.run,args.split,args.output)
                elif args.command=='demo':
                    if not args.image: parser.error('--image required')
                    demo(cfg,args.data,args.run,args.image,args.output or HERE/'demo.jpg')
            except Exception:
                traceback.print_exc()
                return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
