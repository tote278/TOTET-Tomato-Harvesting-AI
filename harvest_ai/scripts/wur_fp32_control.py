"""Exact-input FP32 research controls. Model execution is explicit and offline only."""
from pathlib import Path
import hashlib,json,os
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_input(path,expected_sha):
    if sha(path)!=expected_sha:raise ValueError('input SHA mismatch')
    image=np.load(path,allow_pickle=False)
    if image.shape!=(640,640,3) or image.dtype!=np.uint8 or not image.flags.c_contiguous:raise ValueError('input must be contiguous640HWC UINT8 RGB')
    return np.ascontiguousarray(image.transpose(2,0,1)[None]).astype(np.float32)/255

def validate_raw(raw):
    if raw.shape!=(1,8,8400) or raw.dtype!=np.float32 or not np.isfinite(raw).all():raise ValueError('invalid FP32 raw head shape/dtype/finite')

def parity(pt,onnx):
    validate_raw(pt);validate_raw(onnx)
    delta=np.abs(pt-onnx)
    result={'allclose':bool(np.allclose(pt,onnx,rtol=1e-3,atol=1e-3)),
        'rtol':1e-3,'atol':1e-3,'max_abs':float(delta.max()),'mean_abs':float(delta.mean()),
        'max_bbox_channel_abs_input_px':float(delta[:,:4].max()),'max_class_channel_abs':float(delta[:,4:].max())}
    if not result['allclose']:raise ValueError('PT_ONNX_PARITY_FAIL '+json.dumps(result))
    return result

def decode_rows(rows,letterbox):
    if rows.ndim!=2 or rows.shape[1]!=6 or not np.isfinite(rows).all():raise ValueError('invalid post-NMS rows')
    sx,sy=letterbox['scale_xy'];px,py=letterbox['pad_xy'];height,width=letterbox['original_hw'];output=[]
    if sx<=0 or sy<=0:raise ValueError('invalid letterbox scale')
    for row in rows:
        if row[5] not in (0,1,2,3) or not 0<=row[4]<=1:raise ValueError('invalid class/score')
        box=row[:4].astype(float)
        box[[0,2]]=(box[[0,2]]-px)/sx;box[[1,3]]=(box[[1,3]]-py)/sy
        box[[0,2]]=np.clip(box[[0,2]],0,width);box[[1,3]]=np.clip(box[[1,3]],0,height)
        output.append({'class_id':int(row[5]),'confidence':float(row[4]),'bbox_xyxy_source_px':box.tolist()})
    return output

def operating_points(raw,nms,torch):
    validate_raw(raw);output={}
    for arm,score in (('A',.5),('B',.3)):
        # Upstream NMS mutates tensors. Each operating point gets its own clone.
        tensor=torch.from_numpy(np.ascontiguousarray(raw.copy()))
        rows=nms(tensor,conf_thres=score,iou_thres=.7,classes=None,agnostic=False,
            multi_label=True,max_det=300,nc=4,max_time_img=.05,max_nms=30000,max_wh=7680,
            rotated=False,end2end=False,return_idxs=False)[0]
        output[arm]=rows.detach().cpu().numpy().copy()
    return output

def write_json(path,doc):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(doc,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())

def validate_members(text,members):
    if hashlib.sha256(text.encode('utf-8')).hexdigest()!='96209aa10341f1f5e9a9ddfbfa95eeb7f27a046899eedd1f7d4e1e5eac08efd1':raise ValueError('frozen cohort SHA changed')
    original=json.loads(text)['members']
    if len(members)!=104 or [m['image_id'] for m in members]!=[m['image_id'] for m in original]:raise ValueError('wrong104cohort')
    for actual,expected in zip(members,original):
        if any(actual.get(k)!=v for k,v in expected.items()):raise ValueError('frozen member metadata changed')

def preflight(workspace,protocol,expected_sha):
    import importlib.metadata
    from harvest_ai.pi_staging.wur.validation104_checkpoint import safe
    if sha(protocol)!=expected_sha:raise ValueError('protocol SHA mismatch')
    plan=json.loads(Path(protocol).read_text(encoding='utf-8'))
    validate_members(plan['original_frozen_protocol_text'],plan['members'])
    if plan['operating_points']!={'A':.5,'B':.3} or plan['nms_iou']!=.7 or plan['parity']!={'rtol':1e-3,'atol':1e-3}:raise ValueError('frozen controls changed')
    if plan['pt_sha256']!='f5a99d4bfa106d4ea360756cdb67fa5b61385ff02f78a22113b36cdea6e4fab8' or plan['hef_sha256']!='6cd7f43b1f4d521cde996ee8c1292a7031d157dc874059419c995a60b43ffd35':raise ValueError('foreign WUR model')
    for name,value in plan['bindings'].items():
        if sha(safe(workspace,name))!=value:raise ValueError('source/model/artifact binding changed:'+name)
    for name,value in plan['environment']['source_sha256'].items():
        if sha(name)!=value:raise ValueError('installed source changed:'+name)
    for package,version in plan['environment']['packages'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('environment package changed:'+package)
    for m in plan['members']:
        load_input(safe(workspace,m['input_file']),m['expected_npy_input_sha256'])
        w,h=m['exif_oriented_size'];r=min(640/w,640/h);rw,rh=max(1,round(w*r)),max(1,round(h*r))
        expected={'original_hw':[h,w],'input_hw':[640,640],'scale_xy':[rw/w,rh/h],'pad_xy':[(640-rw)//2,(640-rh)//2]}
        if m['letterbox']!=expected:raise ValueError('letterbox differs')
    if plan['reused_A_ids']!=[123,201,281,316,632,691]:raise ValueError('canonical6reuse required')
    return plan,{'status':'PASS_CHECK_ONLY','input_count':104,'all_bindings_verified':True,'model_loaded':False,
        'inference_started':False,'SSH_SCP_Hailo_calls':0,'READY_FOR_CUT':False}

def execute(workspace,protocol,expected_sha):
    import sys,time,traceback
    from harvest_ai.pi_staging.wur.validation104_checkpoint import safe
    plan,checked=preflight(workspace,protocol,expected_sha)
    output=safe(workspace,plan['output_relative']);output.mkdir(exist_ok=False)
    write_json(output/'preflight.json',checked)
    write_json(output/'protocol.json',plan)
    stage='MODEL_LOAD';records=[]
    try:
        os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true';os.environ['WANDB_MODE']='disabled'
        import torch,torchvision,onnxruntime as ort
        from ultralytics.utils.nms import non_max_suppression
        sys.path.insert(0,str(workspace/'harvest_ai/scripts'))
        from wur_runtime import yolo_class,check_model
        torch.set_num_threads(2)
        model=yolo_class()(str(safe(workspace,plan['pt_file'])));check_model(model,'detect')
        model.model.cpu().float().eval().fuse(verbose=False)
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(safe(workspace,plan['onnx_file'])),sess_options=options,providers=['CPUExecutionProvider'])
        if session.get_inputs()[0].name!='images' or session.get_inputs()[0].shape!=[1,3,640,640]:raise ValueError('ONNX input contract differs')
        write_json(output/'model_runtime.json',{'task':model.task,'names':model.names,'strides':model.model.stride.tolist(),
            'PT':'CPU_FP32_EVAL_FUSED_AS_PINNED_CONTROL','ONNX_providers':session.get_providers(),
            'torchvision_imported_before_NMS':'torchvision' in sys.modules,'threads':2,'READY_FOR_CUT':False})
        historical=json.loads(safe(workspace,plan['historical_controls_file']).read_text())['models']['detect']['records']
        historical={r['source_image_id']:r for r in historical}
        for member in plan['members']:
            ident=member['image_id'];folder=output/f'image{ident}';folder.mkdir()
            stage='INPUT_VERIFY';x=load_input(safe(workspace,member['input_file']),member['expected_npy_input_sha256'])
            if sha(safe(workspace,plan['pt_file']))!=plan['pt_sha256'] or sha(safe(workspace,plan['onnx_file']))!=plan['onnx_sha256']:raise ValueError('model changed before forward')
            write_json(folder/'attempt.json',{'status':'ATTEMPT_BEFORE_FP32_FORWARD','image_id':ident,
                'protocol_sha256':expected_sha,'input_sha256':member['expected_npy_input_sha256'],
                'pt_sha256':plan['pt_sha256'],'onnx_sha256':plan['onnx_sha256']})
            stage='PT_ONNX_FORWARD';start=time.perf_counter()
            with torch.no_grad():pt=model.model(torch.from_numpy(x))[0].detach().cpu().numpy().copy()
            pt_ms=(time.perf_counter()-start)*1000;start=time.perf_counter()
            onnx=session.run(None,{'images':x})[0];onnx_ms=(time.perf_counter()-start)*1000
            with (folder/'raw_fp32.npz').open('xb') as f:
                np.savez_compressed(f,pt=pt,onnx=onnx);f.flush();os.fsync(f.fileno())
            write_json(folder/'returned.json',{'image_id':ident,'pt_ms':pt_ms,'onnx_ms':onnx_ms,'raw_sha256':sha(folder/'raw_fp32.npz')})
            stage='PARITY';comparison=parity(pt,onnx);write_json(folder/'parity.json',comparison)
            stage='NMS';pt_rows=operating_points(pt,non_max_suppression,torch);onnx_rows=operating_points(onnx,non_max_suppression,torch)
            parsed={backend:{arm:decode_rows(rows,member['letterbox']) for arm,rows in arms.items()} for backend,arms in (('PT',pt_rows),('ONNX',onnx_rows))}
            legacy=historical.get(ident)
            if legacy is not None:
                if legacy['input_sha256']!=member['expected_npy_input_sha256'] or legacy['pt_onnx_allclose']!='PASS':raise ValueError('historical control binding differs')
                # Audit consistency but never replace the approved historical0.50record.
                if parsed['PT']['A']!=legacy['fp32_reference_instances']:raise ValueError('historical6control replay differs; fail-stop without substitution')
            record={'image_id':ident,'sample_id':member['sample_id'],'input_file':member['input_file'],
                'input_sha256':member['expected_npy_input_sha256'],'source_image_sha256':member['source_image_sha256'],
                'pt_sha256':plan['pt_sha256'],'onnx_sha256':plan['onnx_sha256'],
                'raw_file':(folder/'raw_fp32.npz').relative_to(output).as_posix(),'raw_sha256':sha(folder/'raw_fp32.npz'),
                'parity':comparison,'timing_forward_only':{'pt_ms':pt_ms,'onnx_ms':onnx_ms},
                'PT':parsed['PT'],'ONNX':parsed['ONNX'],
                'canonical_FP32_A':legacy['fp32_reference_instances'] if legacy else parsed['PT']['A'],
                'canonical_FP32_A_source':'HISTORICAL_SAME_INPUT_050_REUSED' if legacy else 'NEW_EXACT_INPUT_PT_FP32',
                'canonical_FP32_B_source':'NEW_NMS030_FROM_RETAINED_PT_RAW_HEAD','READY_FOR_CUT':False}
            write_json(folder/'prediction.json',record)
            write_json(folder/'complete.json',{'status':'PASS_TECHNICAL_NOT_ACCURACY_APPROVAL','image_id':ident,
                'protocol_sha256':expected_sha,'prediction_sha256':sha(folder/'prediction.json'),'raw_sha256':record['raw_sha256']})
            records.append(record);print(json.dumps({'completed':len(records),'image_id':ident,'PT_ONNX':'PASS'}),flush=True)
        write_json(output/'run.json',{'status':'PASS_104_FP32_CONTROLS','records':records,'PT_forwards':104,'ONNX_forwards':104,
            'canonical_A_reused':6,'canonical_A_new':98,'new_B_from_raw':104,'SSH_SCP_Hailo_calls':0,'READY_FOR_CUT':False})
    except BaseException as exc:
        write_json(output/'failure.json',{'stage':stage,'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
            'completed':len(records),'automatic_retry':False,'READY_FOR_CUT':False})
        raise

def main():
    import argparse,sys
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--protocol-sha',required=True);p.add_argument('--execute',action='store_true');p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if a.execute and a.check_only:p.error('choose execute or check-only')
    if a.execute:execute(root,a.protocol,a.protocol_sha)
    else:print(json.dumps(preflight(root,a.protocol,a.protocol_sha)[1],indent=2))
if __name__=='__main__':main()
