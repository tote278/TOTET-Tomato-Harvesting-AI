"""Frame-bound reference measurements and stationary fruit observations."""

import csv
import math
from statistics import mean, median, stdev
from time import monotonic
from uuid import uuid4

import numpy as np

from . import FLAGS
from .geometry import aligned_points, box_in_source, depth_details, depth_layer_codes, inspect_pixel
from .samples import RUNTIME, publish, safe_directory, save_sample, sha256, write_json

TIMEOUT_SECONDS = 30
MAX_ROI_PIXELS = 65536
MEASUREMENTS = RUNTIME/'measurements'


def measurement_config(frame, data):
    target, frames, selection = data.get('target'), data.get('frames'), data.get('selection')
    if type(frames) is not int or not 2 <= frames <= 120:
        raise ValueError('Expected 2–120 frames')
    if not isinstance(selection, list):
        raise ValueError('Select a native pixel, ROI or fruit box')
    z, uncertainty = data.get('reference_z_mm'), data.get('uncertainty_mm')
    if target == 'reference':
        if not (type(z) in (int, float) and frame.k.minimum_m*1000 <= z <= frame.k.maximum_m*1000
                and type(uncertainty) in (int, float) and 0 < uncertainty <= z):
            raise ValueError('Measured reference Z within the configured range and positive uncertainty (mm) required')
        valid = all(type(p) is int for p in selection)
        if valid and len(selection) == 2:
            u, v = selection
            valid = 0 <= u < frame.k.width and 0 <= v < frame.k.height
        elif valid and len(selection) == 4:
            l, t, r, b = selection
            valid = (0 <= l < r <= frame.k.width and 0 <= t < b <= frame.k.height
                     and 12 <= (r-l)*(b-t) <= MAX_ROI_PIXELS)
        else:
            valid = False
        if not valid:
            raise ValueError('Select an in-bounds native pixel or a 12–65536 pixel rectangle')
    elif target == 'fruit':
        if z is not None or uncertainty is not None:
            raise ValueError('Fruit stability does not accept a reference distance')
        if len(selection) != 4 or not all(type(v) in (int, float) for v in selection):
            raise ValueError('Expected a source-coordinate fruit box')
        shape = frame.depth.shape
        if box_in_source(selection, shape, shape) != selection:
            raise ValueError('Fruit box outside source frame')
    else:
        raise ValueError('Unknown measurement target')
    return dict(target=target, frames=frames, selection=selection[:], reference_z_mm=z,
                uncertainty_mm=uncertainty, unit='mm')


def manual_roi(frame, rect):
    l, t, r, b = rect
    y, x = np.ogrid[t:b, l:r]
    depth, xyz = frame.depth[t:b, l:r], frame.xyz[t:b, l:r]
    good, _ = aligned_points(depth, xyz, x, y, frame.k)
    stats = depth_details(depth, np.ones(depth.shape, dtype=bool), good, frame.k)
    fraction = float(good.mean())
    codes = depth_layer_codes(stats)
    if good.sum() < 12 or fraction < .55:
        codes.insert(0, 'ROI_INSUFFICIENT_SUPPORT')
    if codes:
        return dict(stats, status='DEPTH_INVALID', xyz=None, pixel=None, range_m=None,
                    valid_fraction=fraction, reason_codes=codes)
    # Return the actual aligned pixel with Z closest to the median of the selected plane.
    yy, xx = np.where(good)
    deviation = np.abs(depth[yy, xx]-stats['depth_median_m'])
    candidates = np.flatnonzero(deviation <= deviation.min()+.0005)
    distance_to_center = (xx[candidates]+.5-(r-l)/2)**2 + (yy[candidates]+.5-(b-t)/2)**2
    picked = candidates[np.argmin(distance_to_center)]
    result = inspect_pixel(frame, int(xx[picked]+l), int(yy[picked]+t))
    return {**stats, **result, 'valid_fraction': fraction}


def iou(a, b):
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    common = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return common/(area_a+area_b-common)


def observation(frame, metadata, config):
    selection, match = config['selection'], None
    if config['target'] == 'fruit':
        hits = [p for p in metadata['predictions'] if iou(selection, p['bbox_xyxy']) >= .5]
        if len(hits) == 1 and hits[0]['surface']['frame_id'] == frame.frame_id:
            match = hits[0]
            result = match['surface']
        else:
            code = 'WINDOW_AMBIGUOUS' if len(hits) > 1 else 'WINDOW_NO_MATCH' if not hits else 'FRAME_MISMATCH'
            result = dict(status='DEPTH_INVALID', xyz=None, reason_codes=[code])
    elif len(selection) == 2:
        result = inspect_pixel(frame, *selection)
    else:
        result = manual_roi(frame, selection)
    xyz = [v*1000 for v in result['xyz']] if result['xyz'] is not None else None
    reference = config['reference_z_mm']
    error = xyz[2]-reference if xyz is not None and reference is not None else None
    return dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns),
                captured_utc=metadata.get('captured_utc'), status=result['status'],
                valid_fraction=result.get('valid_fraction'), reason_codes=result.get('reason_codes', []),
                xyz_mm=xyz, range_mm=result['range_m']*1000 if xyz is not None else None,
                signed_error_mm=error, absolute_error_mm=abs(error) if error is not None else None,
                depth_clusters=result.get('depth_clusters'), pixel=result.get('pixel'),
                prediction_id=match['prediction_id'] if match else None,
                prediction_box=match['bbox_xyxy'] if match else None,
                class_name=match['class_name'] if match else None)


def stats(values):
    return dict(mean=mean(values), median=median(values), sample_std=stdev(values) if len(values) > 1 else None) if values else None


class Series:
    def __init__(self, config, anchor, metadata, now=None, *, after_ns=None):
        self.id = 'measure-'+uuid4().hex
        self.config = config
        self.anchor = anchor.frame_id
        self.camera = metadata['camera']
        self.detector = metadata.get('detector')
        self.session_id = self.camera['session_id']
        self.last_ns = anchor.timestamp_ns if after_ns is None else after_ns
        self.deadline = (monotonic() if now is None else now) + TIMEOUT_SECONDS
        self.state, self.reason = 'COLLECTING', None
        self.rows, self.seen = [], {self.anchor}
        self.sample = None
        self.sample_valid = False

    def interrupt(self, reason):
        if self.state == 'COLLECTING':
            self.state, self.reason = 'INTERRUPTED', reason

    def check_deadline(self, now):
        if now >= self.deadline:
            self.interrupt('MEASUREMENT_TIMEOUT')

    def consume(self, frame, metadata):
        if self.state != 'COLLECTING':
            return
        if metadata['camera']['session_id'] != self.session_id:
            self.interrupt('CAMERA_SESSION_CHANGED')
            return
        if frame.timestamp_ns <= self.last_ns or frame.frame_id in self.seen:
            return
        self.last_ns = frame.timestamp_ns
        self.seen.add(frame.frame_id)
        row = observation(frame, metadata, self.config)
        self.rows.append(row)
        valid = row['xyz_mm'] is not None
        if self.sample is None or (valid and not self.sample_valid):
            self.sample, self.sample_valid = (frame, metadata), valid
        if len(self.rows) == self.config['frames']:
            self.state = 'COMPLETE'

    def result(self):
        valid = [r for r in self.rows if r['xyz_mm'] is not None]
        fractions = [r['valid_fraction'] for r in self.rows if r['valid_fraction'] is not None]
        errors = [r['absolute_error_mm'] for r in valid if r['absolute_error_mm'] is not None]
        summary = dict(observed_frames=len(self.rows), valid_frames=len(valid),
                       valid_frame_fraction=len(valid)/len(self.rows) if self.rows else None,
                       mean_roi_valid_fraction=mean(fractions) if fractions else None,
                       x_mm=stats([r['xyz_mm'][0] for r in valid]),
                       y_mm=stats([r['xyz_mm'][1] for r in valid]),
                       z_mm=stats([r['xyz_mm'][2] for r in valid]),
                       range_mm=stats([r['range_mm'] for r in valid]),
                       mean_absolute_error_mm=mean(errors) if errors else None)
        return dict(schema='totet.v5.measurement_v1', series_id=self.id, state=self.state, reason=self.reason,
                    anchor_frame_id=self.anchor, camera=self.camera, detector=self.detector,
                    config=self.config, reference_provenance='OPERATOR_REPORTED' if self.config['target'] == 'reference' else None,
                    physical_identity='UNVERIFIED', accuracy_acceptance='UNKNOWN',
                    summary=summary, observations=list(self.rows), **FLAGS)


def export_measurement(report, sample, *, root=MEASUREMENTS, data_kind='ZED2_LIVE'):
    final, stage = safe_directory(root, report['series_id'])
    frame, metadata = sample
    saved = save_sample(frame, metadata, point_cloud=True, root=stage/'sample', data_kind=data_kind)
    manifest = saved/'manifest.json'
    value = dict(report, sample=dict(frame_id=frame.frame_id,
                                     manifest=manifest.relative_to(stage).as_posix(),
                                     sha256=sha256(manifest)))
    write_json(stage/'measurement.json', value)
    fields = ['frame_id', 'timestamp_ns', 'captured_utc', 'status', 'reason_codes', 'valid_fraction',
              'x_mm', 'y_mm', 'z_mm', 'range_mm', 'reference_z_mm', 'uncertainty_mm',
              'signed_error_mm', 'absolute_error_mm', 'prediction_id']
    with (stage/'measurement.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report['observations']:
            x, y, z = row['xyz_mm'] or (None, None, None)
            values = {field: row.get(field) for field in fields}
            values.update(x_mm=x, y_mm=y, z_mm=z, reason_codes='|'.join(row['reason_codes']),
                          reference_z_mm=report['config']['reference_z_mm'],
                          uncertainty_mm=report['config']['uncertainty_mm'])
            writer.writerow(values)
    return publish(stage, final)
