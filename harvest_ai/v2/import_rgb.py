"""Copy explicitly supplied RGB images into a NEW isolated pilot bundle. No labels generated."""
from __future__ import annotations
import argparse,json,shutil,tempfile
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
from PIL import Image,ImageOps
from .validator import ROOT,sha256,object_hash,orientation_matrix,validate_bundle,capture_time


def utc():return datetime.now(timezone.utc).isoformat()


def exif_timestamp(exif):
    return capture_time(exif)


def import_images(source,output,data_kind='REAL_PILOT',plant_id=None,session_id=None,cultivar=None):
    source,output=Path(source).resolve(),Path(output).resolve()
    if data_kind not in ('REAL_PILOT','SYNTHETIC_TEST'):raise ValueError('unsupported data kind')
    if not (ROOT/'pilot/real').resolve().is_relative_to(ROOT):raise ValueError('real pilot namespace cannot redirect outside V2')
    if data_kind=='REAL_PILOT':
        if not output.is_relative_to((ROOT/'pilot/real').resolve()):raise ValueError('real output must stay below harvest_ai/v2/pilot/real')
        if source.is_relative_to((ROOT/'tests').resolve()) or any('synthetic' in part.lower() for part in source.parts):raise ValueError('synthetic/test source cannot enter real pilot')
    elif not output.is_relative_to(Path(tempfile.gettempdir()).resolve()) and not output.is_relative_to((ROOT/'tests/fixtures').resolve()):
        raise ValueError('synthetic output must stay in system temp or V2 test fixtures')
    if data_kind=='SYNTHETIC_TEST' and output.is_relative_to((ROOT/'pilot/real').resolve()):raise ValueError('synthetic fixtures cannot enter real pilot')
    if output.exists():raise ValueError('refusing existing prepared pilot output')
    if output.is_relative_to(source):raise ValueError('output must not be inside source')
    if not source.is_dir():raise ValueError('source must be an explicit image directory')
    paths=sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'))
    if not paths:raise ValueError('no supported RGB images in source directory (nonrecursive)')
    # Stage outside final name. Failure leaves an explicitly named incomplete directory, never a valid manifest.
    output.parent.mkdir(parents=True,exist_ok=True);stage=output.parent/(output.name+'.INCOMPLETE-'+uuid4().hex[:10]);stage.mkdir()
    files=[];frames=[];coverage=[];seen=set()
    for path in paths:
        raw_hash=sha256(path)
        if raw_hash in seen:raise ValueError(f'exact duplicate input pixels/file bytes: {path.name}; incomplete bundle retained at {stage}')
        seen.add(raw_hash);frame_id='frame-'+uuid4().hex;original=Path('media/originals')/(frame_id+path.suffix.lower());rgb_path=Path('media/rgb')/(frame_id+'.png')
        (stage/original).parent.mkdir(parents=True,exist_ok=True);(stage/rgb_path).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,stage/original)
        if sha256(stage/original)!=raw_hash:raise ValueError('source changed while importing; incomplete bundle retained')
        with Image.open(stage/original) as image:
            if getattr(image,'n_frames',1)!=1:raise ValueError('multi-frame images are not supported; choose one source frame explicitly')
            width,height=image.size;exif=image.getexif();code=exif.get(274,1);transform=orientation_matrix(code,width,height)
            # Some formats put DateTimeOriginal in the nested EXIF IFD.
            try:details={**dict(exif),**dict(exif.get_ifd(34665))}
            except (KeyError,TypeError,ValueError):details=dict(exif)
            captured,raw_time,time_status,time_reason=exif_timestamp(details)
            rgb=ImageOps.exif_transpose(image).convert('RGB');rgb.save(stage/rgb_path,format='PNG')
            frame={'frame_id':frame_id,'width':rgb.width,'height':rgb.height,'coordinate_convention':'oriented_rgb_pixel_centers_xy_bbox_half_open',
                'raw':{'path':original.as_posix(),'sha256':raw_hash,'width':width,'height':height,'exif_orientation':code,'exif_orientation_present':274 in exif},
                'rgb':{'path':rgb_path.as_posix(),'sha256':sha256(stage/rgb_path)},'raw_to_oriented':transform,
                'captured_utc':captured,'timestamp_raw':raw_time,'timestamp_status':time_status,'timestamp_reason':time_reason,
                'camera_id':None,'camera_make':str(exif[271]) if exif.get(271) else None,'camera_model':str(exif[272]) if exif.get(272) else None,
                'depth':None,'import_provenance':{'tool':'totet.v2.import_rgb','imported_utc':utc(),'original_filename':path.name,'original_path':str(path)}}
            frames.append(frame)
        for ref,role in [(original,'RAW_RGB'),(rgb_path,'ORIENTED_RGB')]:files.append({'path':ref.as_posix(),'sha256':sha256(stage/ref),'bytes':(stage/ref).stat().st_size,'role':role})
        coverage.append({'coverage_id':'coverage-'+uuid4().hex,'frame_id':frame_id,'task':'all','region_xyxy_px':None,'status':'unknown','evidence_ids':[]})
    capture={'farm_id':None,'plant_id':plant_id,'capture_session_id':session_id,'truss_id':None,'cultivar':cultivar,'split_group_id':None}
    capture['unknown_reasons']={key:'UNKNOWN: not supplied or not verified; no identity inferred' for key,value in capture.items() if value is None}
    bundle={'namespace':'totet.cherry_pedicel.annotation_bundle','schema_version':'2.0.0-draft.1','data_kind':data_kind,'synthetic_fixture':data_kind=='SYNTHETIC_TEST',
        'dataset_id':'TOTET_CHERRY_PEDICEL_V2_PILOT','release_id':'pilot-'+uuid4().hex,'bundle_id':'bundle-'+uuid4().hex,'created_utc':utc(),
        'capture':capture,'protocol':{'status':'PROTOCOL_PENDING','protocol_id':None,'source':None,'approval':None},'source_files':files,'source_manifest_sha256':object_hash(files),
        'frames':frames,'entities':[],'observations':[],'associations':[],'evidence':[],'review_events':[],'coverage':coverage,'cut_candidates':[],
        'coverage_complete':False,'execution_authorized':False,'READY_FOR_CUT':False}
    result=validate_bundle(bundle,stage,allow_synthetic=data_kind=='SYNTHETIC_TEST')
    if not result['valid']:raise ValueError('import validation failed: '+'; '.join(result['errors']))
    with (stage/'manifest.json').open('x',encoding='utf-8') as stream:json.dump(bundle,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
    # rename is same-parent, atomic and never replaces an existing directory on Windows.
    if output.exists():raise ValueError('output appeared during import; refusing replacement')
    stage.rename(output);return output/'manifest.json'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plant-id');p.add_argument('--session-id');p.add_argument('--cultivar');a=p.parse_args()
    try:path=import_images(a.source,a.output,plant_id=a.plant_id,session_id=a.session_id,cultivar=a.cultivar)
    except (ValueError,OSError) as exc:p.exit(1,f'FAIL: {exc}\n')
    print(f'PASS new RGB pilot manifest: {path}\nPROTOCOL_PENDING; no labels, training or cutting authorization created.')


if __name__=='__main__':main()
