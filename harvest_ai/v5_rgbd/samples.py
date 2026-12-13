"""Publish a self-contained, lossless RGB-D sample and bridge it to V4 review."""

import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
from uuid import uuid4

from PIL import Image
import numpy as np

from . import FLAGS
from .camera import utc_from_ns
from .engine import sha256

RUNTIME = Path(__file__).resolve().parent / 'runtime'
SAMPLES = RUNTIME / 'samples'
EXPORTS = RUNTIME / 'v4_exports'
FRAME_ID = re.compile(r'zed-[0-9a-f]{32}-[0-9]{6,}')


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def safe_directory(root, name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', name) or PureWindowsPath(name).is_reserved():
        raise ValueError('Invalid output name')
    root = root.absolute()
    target = root / name
    if target.resolve() != target or target.exists():
        raise FileExistsError(f'Refusing existing or redirected output: {target}')
    root.mkdir(parents=True, exist_ok=True)
    stage = root / f'.incomplete-{uuid4().hex}'
    stage.mkdir()
    return target, stage


def publish(stage, target):
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    stage.rename(target)
    return target


def save_sample(frame, metadata, *, point_cloud=False, root=SAMPLES, data_kind='ZED2_LIVE'):
    if (metadata['frame_id'] != frame.frame_id or metadata['timestamp_ns'] != str(frame.timestamp_ns)
            or not FRAME_ID.fullmatch(frame.frame_id)
            or any(p['surface']['frame_id'] != frame.frame_id for p in metadata['predictions'])):
        raise ValueError('Sample metadata does not match frame')
    target, stage = safe_directory(root, frame.frame_id)
    Image.fromarray(frame.rgb).save(stage / 'left.png')
    np.save(stage / 'depth_m.npy', frame.depth, allow_pickle=False)
    names = ['left.png', 'depth_m.npy', 'predictions.json']
    if point_cloud:
        np.save(stage / 'xyz_m.npy', frame.xyz, allow_pickle=False)
        names.append('xyz_m.npy')
    write_json(stage / 'predictions.json', dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns),
               detector=metadata['detector'], predictions=metadata['predictions']))
    value = {key: v for key, v in metadata.items() if key != 'predictions'}
    value.update(schema='totet.v5.rgbd_sample_v1', data_kind=data_kind, **FLAGS)
    value['files'] = {name: dict(sha256=sha256(stage/name), bytes=(stage/name).stat().st_size) for name in names}
    value['rectified_rgb_pixels_sha256'] = hashlib.sha256(frame.rgb.tobytes()).hexdigest()
    write_json(stage / 'manifest.json', value)
    return publish(stage, target)


def load_sample(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError('Redirected sample')
    manifest = path / 'manifest.json'
    if manifest.resolve() != manifest:
        raise ValueError('Redirected sample manifest')
    manifest_bytes = manifest.read_bytes()
    value = json.loads(manifest_bytes)
    if (value['schema'] != 'totet.v5.rgbd_sample_v1' or value['data_kind'] != 'ZED2_LIVE'
            or not FRAME_ID.fullmatch(value['frame_id']) or value['camera']['camera_model'] != 'ZED 2'
            or value['camera']['unit'] != 'm' or value['camera']['coordinate_system'] != 'IMAGE'):
        raise ValueError('Expected a native V5 ZED 2 sample')
    files = value['files']
    if set(files) not in ({'left.png', 'depth_m.npy', 'predictions.json'},
                          {'left.png', 'depth_m.npy', 'predictions.json', 'xyz_m.npy'}):
        raise ValueError('Unexpected sample files')
    for name, record in files.items():
        target = path / name
        if target.resolve() != target or target.stat().st_size != record['bytes'] or sha256(target) != record['sha256']:
            raise ValueError(f'Sample digest/size mismatch: {name}')
    prediction_bytes = (path/'predictions.json').read_bytes()
    if hashlib.sha256(prediction_bytes).hexdigest() != files['predictions.json']['sha256']:
        raise ValueError('Predictions changed while reading sample')
    prediction = json.loads(prediction_bytes)
    keys = ['frame_id', 'timestamp_ns', 'detector']
    if (any(prediction[key] != value[key] for key in keys)
            or any(p['surface']['frame_id'] != value['frame_id'] for p in prediction['predictions'])):
        raise ValueError('Prediction belongs to another frame')
    return path, value, prediction, hashlib.sha256(manifest_bytes).hexdigest()


def prepare_v4(samples, name, *, root=EXPORTS):
    from harvest_ai.v4.catalog import Catalog, PROTOCOL
    from .engine import DIGEST

    target, stage = safe_directory(root, name)
    (stage / 'images').mkdir()
    frames, sources = [], []
    for item in samples:
        source, manifest, prediction, manifest_digest = load_sample(item)
        frame_id = manifest['frame_id']
        relative = f'images/{frame_id}.png'
        path = stage / relative
        if path.exists():
            raise ValueError('Duplicate frame ID')
        shutil.copyfile(source/'left.png', path)
        rgb = manifest['files']['left.png']
        if sha256(path) != rgb['sha256']:
            raise ValueError('Source RGB changed while preparing catalog')
        camera = manifest['camera']
        detector = prediction['detector']
        proposals = []
        if ((detector and detector['sha256'] != DIGEST)
                or (not detector and prediction['predictions'])):
            raise ValueError('Unsupported model provenance')
        for p in prediction['predictions']:
            proposals.append(dict(prediction_id=p['prediction_id'], candidate_id=p['prediction_id'],
                                  bbox=p['bbox_xyxy'], class_name=p['class_name'],
                                  confidence=p['confidence'], model_sha256=detector['sha256']))
        frames.append(dict(frame_id=frame_id, view_id=frame_id,
                           captured_utc=utc_from_ns(int(manifest['timestamp_ns'])),
                           width=camera['intrinsics']['width'], height=camera['intrinsics']['height'],
                           source=dict(path=relative, **rgb, source_ref=f'V5:{frame_id}:sha256={manifest_digest}',
                                       source_split='UNASSIGNED', current_split='UNASSIGNED', historical_splits=[],
                                       license='UNKNOWN: research capture rights require confirmation',
                                       group_id='V5_UNVERIFIED_CAPTURE_LINEAGE'), predictions=proposals))
        sources.append(dict(frame_id=frame_id, manifest_path=str(source/'manifest.json'),
                            manifest_sha256=manifest_digest, files=manifest['files']))
    value = dict(schema='totet.v4.fruit_first_catalog_v1', data_kind='REAL_OFFLINE',
                 protocol_sha256=sha256(PROTOCOL), parent_v2=None, frames=frames)
    write_json(stage/'catalog.json', value)
    write_json(stage/'v5_sources.json', dict(status='RESEARCH_ONLY', physical_identity='UNVERIFIED',
               verified_gt_count=0, catalog_sha256=sha256(stage/'catalog.json'), sources=sources, **FLAGS))
    Catalog(stage/'catalog.json')
    return publish(stage, target)/'catalog.json'
