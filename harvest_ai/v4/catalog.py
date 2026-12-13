"""Pinned offline RGB/proposal catalog and read-only V2 snapshot adapter."""
from __future__ import annotations
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from PIL import Image, ImageOps
from harvest_ai.v2.validator import load_json, canonical, safe_path, validate_bundle
from harvest_ai.v2.store import SnapshotStore
from harvest_ai.v2.active_vision import parse_utc
from harvest_ai.v2.offline_output import new_offline_output_path
from .schema import CATALOG_CHECKER

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=ROOT/'harvest_ai/v2/docs/ELONGATED_PEDICEL_PROTOCOL_PROPOSED.md'
SHA_PATTERN=__import__('re').compile(r'^[a-f0-9]{64}$')
ID_PATTERN=__import__('re').compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, value):
    with Path(path).open('x',encoding='utf-8') as f:
        f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())


def require_keys(value, keys, context):
    if not isinstance(value,dict) or set(value)!=set(keys.split()):raise ValueError('Strict fields required: '+context)


def identifier(value):return isinstance(value,str) and bool(ID_PATTERN.fullmatch(value))
def sha(value):return isinstance(value,str) and bool(SHA_PATTERN.fullmatch(value))


def local_path(root, relative):
    if not isinstance(relative,str) or not relative or '\\' in relative or relative.startswith('/'):
        raise ValueError('Unsafe relative path')
    parts=relative.split('/')
    if any(not p or p in ('.','..') or ':' in p or p.endswith(('.',' ')) or
           any(c in p for c in '<>"|?*') or PureWindowsPath(p).is_reserved() for p in parts):
        raise ValueError('Unsafe path / Windows alias')
    path=safe_path(root,relative)
    if path!=Path(root).absolute().joinpath(*parts) or path.is_symlink():raise ValueError('Redirected source path')
    return path


def point(xy, frame):
    try:valid=(len(xy)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in xy) and
               0<=xy[0]<frame['width'] and 0<=xy[1]<frame['height'])
    except (TypeError,ValueError,OverflowError):valid=False
    if not valid:raise ValueError('Point must be finite and inside oriented RGB')


def box(xyxy, frame):
    try:valid=(len(xyxy)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in xyxy) and
        0<=xyxy[0]<xyxy[2]<=frame['width'] and 0<=xyxy[1]<xyxy[3]<=frame['height'])
    except (TypeError,ValueError,OverflowError):valid=False
    if not valid:raise ValueError('Fruit bbox must identify one visible fruit within oriented RGB')


class Catalog:
    def __init__(self,path,*,allow_synthetic=False):
        self.path=Path(path).absolute(); self.root=self.path.parent
        if self.path.resolve()!=self.path or self.root.resolve()!=self.root:raise ValueError('Redirected catalog')
        if self.path.stat().st_size>8*1024*1024:raise ValueError('Catalog size limit 8MiB')
        self.sha256=digest(self.path); self.value=load_json(self.path)
        value=self.value
        self._canonical=canonical(value)
        errors=list(CATALOG_CHECKER.iter_errors(value))
        if errors:raise ValueError('Catalog schema: '+errors[0].message)
        require_keys(value,'schema data_kind protocol_sha256 parent_v2 frames','catalog')
        if value['schema']!='totet.v4.fruit_first_catalog_v1':raise ValueError('Catalog schema mismatch')
        if value['data_kind'] not in ('REAL_OFFLINE','SYNTHETIC_TEST'):raise ValueError('Offline data kind required')
        self.fixture=value['data_kind']=='SYNTHETIC_TEST'
        if self.fixture and (not allow_synthetic or not self.root.is_relative_to(Path(tempfile.gettempdir()).resolve())):
            raise ValueError('Synthetic catalogs only in explicitly enabled system temporary directories')
        if value['protocol_sha256']!=digest(PROTOCOL):raise ValueError('Protocol SHA mismatch')
        if value['parent_v2'] is not None:
            require_keys(value['parent_v2'],'bundle_id snapshot_sha256 source_manifest_sha256 predictions_sha256','V2 parent')
            if not all(sha(value['parent_v2'][k]) for k in ('snapshot_sha256','source_manifest_sha256')):raise ValueError('V2 parent hash required')
            if value['parent_v2']['predictions_sha256'] is not None and not sha(value['parent_v2']['predictions_sha256']):raise ValueError('Prediction cache hash required')
        if not isinstance(value['frames'],list) or not 1<=len(value['frames'])<=2000:raise ValueError('Expected 1..2000 offline frames')
        self.frames={}; views=set(); hashes=set(); predictions=set(); groups={}
        for frame in value['frames']:
            require_keys(frame,'frame_id view_id captured_utc width height source predictions','frame')
            if not identifier(frame['frame_id']) or not identifier(frame['view_id']):raise ValueError('Frame/view ID required')
            if frame['frame_id'] in self.frames or frame['view_id'] in views:raise ValueError('Duplicate frame/view ID')
            if frame['captured_utc'] is not None:parse_utc(frame['captured_utc'])
            if any(type(frame[k]) is not int or not 1<=frame[k]<=30000 for k in ('width','height')):raise ValueError('Invalid dimensions')
            source=frame['source']
            require_keys(source,'path sha256 bytes source_ref source_split current_split historical_splits license group_id','source provenance')
            if not sha(source['sha256']) or source['sha256'] in hashes:raise ValueError('Duplicate/missing source SHA; copies are not new views')
            if type(source['bytes']) is not int or not 0<source['bytes']<=32*1024*1024:raise ValueError('Source image size limit 32MiB')
            for key in ('source_ref','license','group_id'):
                if not isinstance(source[key],str) or not source[key].strip():raise ValueError('Explicit provenance or UNKNOWN required')
            splits={'train','val','test','UNASSIGNED','UNKNOWN'}
            if source['source_split'] not in splits or source['current_split'] not in splits or not isinstance(source['historical_splits'],list) or any(s not in splits for s in source['historical_splits']):
                raise ValueError('Split metadata must remain explicit')
            groups.setdefault(source['group_id'],set()).add(source['current_split'])
            if not isinstance(frame['predictions'],list) or len(frame['predictions'])>1000:raise ValueError('Prediction list required')
            for p in frame['predictions']:
                require_keys(p,'prediction_id candidate_id bbox class_name confidence model_sha256','cached prediction')
                if not identifier(p['prediction_id']) or p['prediction_id'] in predictions or not identifier(p['candidate_id']) or not sha(p['model_sha256']):raise ValueError('Invalid/duplicate prediction provenance')
                if p['class_name'] not in ('l_fully_ripened','l_half_ripened','l_green','tomato'):raise ValueError('Only known fruit prediction semantics accepted')
                if type(p['confidence']) not in (int,float) or not 0<=p['confidence']<=1:raise ValueError('Invalid confidence')
                box(p['bbox'],frame); predictions.add(p['prediction_id'])
            self.frames[frame['frame_id']]=frame; views.add(frame['view_id']); hashes.add(source['sha256'])
        if any(len(values)>1 for values in groups.values()):raise ValueError('Cross-split group conflict; preserve source and quarantine catalog')
        self.assert_unchanged()

    def assert_unchanged(self):
        if (canonical(self.value)!=self._canonical or canonical(list(self.frames.values()))!=canonical(self.value['frames']) or
            self.path.resolve()!=self.path or digest(self.path)!=self.sha256 or digest(PROTOCOL)!=self.value['protocol_sha256']):
            raise ValueError('Catalog or protocol source binding changed')
        for frame in self.frames.values():
            source=frame['source']; path=local_path(self.root,source['path'])
            if path.stat().st_size!=source['bytes'] or digest(path)!=source['sha256']:raise ValueError('RGB source SHA/size mismatch')
            with Image.open(path) as image:
                if getattr(image,'n_frames',1)!=1 or ImageOps.exif_transpose(image).size!=(frame['width'],frame['height']):raise ValueError('EXIF-oriented dimensions mismatch')

    def image(self, frame_id):
        self.assert_unchanged(); frame=self.frames[frame_id]
        with Image.open(local_path(self.root,frame['source']['path'])) as image:
            output=io.BytesIO(); ImageOps.exif_transpose(image).convert('RGB').save(output,'PNG'); return output.getvalue()


def prepare_v2(bundle_root, output, *, allow_synthetic=False, predictions=None):
    """Copy only validated oriented RGB and provenance. Never import annotation as GT."""
    store=SnapshotStore(bundle_root,allow_synthetic=allow_synthetic); current=store.current(); bundle=current['bundle']
    result=validate_bundle(bundle,bundle_root,allow_synthetic=allow_synthetic)
    if not result['valid']:raise ValueError('; '.join(result['errors']))
    prediction_rows={}; prediction_sha=None
    if predictions is not None:
        predictions=Path(predictions)
        if predictions.stat().st_size>8*1024*1024:raise ValueError('Prediction metadata limit 8MiB')
        prediction_sha=digest(predictions); cache=load_json(predictions)
        require_keys(cache,'schema frames','cached fruit predictions')
        if cache['schema']!='totet.v4.cached_fruit_predictions_v1' or not isinstance(cache['frames'],list):raise ValueError('Cached fruit prediction schema mismatch')
        frame_sources={f['frame_id']:f['rgb']['sha256'] for f in bundle['frames']}
        for row in cache['frames']:
            require_keys(row,'frame_id source_sha256 predictions','cached frame')
            if row['frame_id'] in prediction_rows or frame_sources.get(row['frame_id'])!=row['source_sha256']:raise ValueError('Prediction frame/source SHA mismatch or duplicate')
            prediction_rows[row['frame_id']]=row['predictions']
    output=new_offline_output_path(output,v2_root=ROOT/'harvest_ai/v2')
    if allow_synthetic and not output.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()):raise ValueError('Synthetic output must stay temporary')
    if not allow_synthetic and not output.resolve().is_relative_to(ROOT/'harvest_ai/v4/workspaces'):raise ValueError('Real V4 catalogs stay under v4/workspaces')
    if output.exists():raise ValueError('Refusing to overwrite existing V4 workspace')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/('.pending-'+str(uuid4())); stage.mkdir(); frames=[]
    capture=bundle['capture']
    group=capture['split_group_id'] or 'UNKNOWN-'+bundle['bundle_id']
    for index, f in enumerate(bundle['frames']):
        relative=f'images/{f["frame_id"]}.png'; destination=stage/relative; destination.parent.mkdir(exist_ok=True)
        source=safe_path(bundle_root,f['rgb']['path']); shutil.copyfile(source,destination)
        if digest(destination)!=f['rgb']['sha256']:raise ValueError('V2 source changed while preparing')
        captured=f['captured_utc']
        if captured is not None:
            captured=datetime.fromisoformat(captured.replace('Z','+00:00')).astimezone(timezone.utc).isoformat().replace('+00:00','Z')
        frames.append(dict(frame_id=f['frame_id'],view_id=f'view-{index+1}',captured_utc=captured,
            width=f['width'],height=f['height'],source=dict(path=relative,sha256=f['rgb']['sha256'],bytes=destination.stat().st_size,
            source_ref=f'V2:{bundle["bundle_id"]}:{f["rgb"]["path"]}:raw-sha256={f["raw"]["sha256"]}',
            source_split='UNASSIGNED',current_split='UNASSIGNED',historical_splits=[],
            license='UNKNOWN: project capture rights require confirmation',group_id=group),predictions=prediction_rows.get(f['frame_id'],[])))
    value=dict(schema='totet.v4.fruit_first_catalog_v1',data_kind='SYNTHETIC_TEST' if bundle['synthetic_fixture'] else 'REAL_OFFLINE',
        protocol_sha256=digest(PROTOCOL),parent_v2=dict(bundle_id=bundle['bundle_id'],snapshot_sha256=current['sha256'],
        source_manifest_sha256=bundle['source_manifest_sha256'],predictions_sha256=prediction_sha),frames=frames)
    write_json(stage/'catalog.json',value); Catalog(stage/'catalog.json',allow_synthetic=allow_synthetic)
    if output.exists():raise ValueError('Output appeared; staging retained for inspection')
    stage.rename(output); return output/'catalog.json'
