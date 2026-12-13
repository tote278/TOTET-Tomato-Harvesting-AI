"""Bounded live-camera smoke test with raw evidence and optional reference spots."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np

from . import FLAGS
from .camera import CaptureFault, GrabError, Zed
from .engine import Detector, process, telemetry
from .geometry import inspect_pixel
from .samples import RUNTIME, save_sample, write_json


def summarize(values):
    if not values:
        return None
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), min=float(min(values)), max=float(max(values)))


def run_child(options, directory):
    camera = Zed(**options['camera'])
    write_json(directory/'inventory.json', camera.inventory)
    frames, grab_errors, frame_errors, resource_log = [], Counter(), Counter(), []
    spots = options['spots']
    measurements = {row['label']: [] for row in spots}
    sample = None
    with camera:
        write_json(directory/'opened.json', camera.metadata)
        detector = None if options['rgbd_only'] else Detector(options['device'])
        harvest = None
        if options.get('harvest'):
            from .harvest_models import HarvestVision
            harvest = HarvestVision(detector.device, cnn_compare=options.get('cnn_compare', False))
        start = perf_counter()
        resources = telemetry()
        resource_log.append(resources)
        sampled = perf_counter()
        frame_start, frame_end = None, None
        while perf_counter()-start < options['seconds'] and len(frames) < options['frames']:
            if perf_counter()-sampled >= 1.5:
                resources = telemetry()
                resource_log.append(resources)
                sampled = perf_counter()
            try:
                frame, data = process(camera, detector, resources, harvest)
            except GrabError as exc:
                grab_errors[str(exc)] += 1
                if isinstance(exc, CaptureFault) and exc.state == 'DISCONNECTED':
                    break
                sleep(.03)
                continue
            except ValueError as exc:
                frame_errors[str(exc)] += 1
                sleep(.03)
                continue
            for spot in spots:
                pixel = inspect_pixel(frame, spot['u'], spot['v'])
                measurements[spot['label']].append(dict(**pixel, reference_z_m=spot['reference_z_m']))
            now = perf_counter()
            frame_start = now if frame_start is None else frame_start
            frame_end = now
            frames.append(data)
        if frames:
            sample = save_sample(frame, data, point_cloud=True, root=directory/'samples').name
    intervals = [int(b['timestamp_ns'])-int(a['timestamp_ns']) for a, b in zip(frames, frames[1:])]
    count = len(frames)
    qualities = [row['depth_quality'] for row in frames]
    ranges = [row['depth_percentiles_m'] for row in qualities if row['depth_percentiles_m']]
    synced = sum(all(t == f['timestamp_ns'] for t in f['mat_timestamps_ns']) for f in frames)
    checked = sum(q['sampled_aligned'] for q in qualities)
    eligible = sum(q['sampled_valid_depth'] for q in qualities)
    depth_status = 'PASS' if any(q['valid_fraction'] > 0 for q in qualities) else 'FAIL'
    aligned_status = 'UNKNOWN' if not eligible else 'PASS' if checked / eligible >= .95 else 'FAIL'
    comparisons = {}
    for spot in spots:
        observed = [r['depth_m'] for r in measurements[spot['label']] if r['depth_m'] is not None]
        reference = spot['reference_z_m']
        comparisons[spot['label']] = dict(observed_z_m=summarize(observed), reference_z_m=reference,
                                          signed_error_m=summarize([z-reference for z in observed])
                                          if reference is not None else None)
    report = dict(camera_open='PASS', depth_valid=depth_status, alignment=aligned_status,
                  sdk_mat_timestamps='UNKNOWN' if not count or synced != count else 'PASS',
                  yolo_rgbd='UNKNOWN' if options['rgbd_only'] else 'PASS' if count else 'FAIL',
                  reference_error='MEASURED' if any(r['signed_error_m'] for r in comparisons.values()) else 'UNKNOWN',
                  real_world_accuracy='UNKNOWN', grab_errors=dict(grab_errors), rejected_frames=dict(frame_errors),
                  frames=count, fully_timestamp_bound=synced, sample=sample,
                  pipeline_fps=(count-1)/(frame_end-frame_start) if count > 1 else None,
                  captured_timestamp_fps=1e9*len(intervals)/sum(intervals) if intervals else None,
                  timings={key: summarize([row['metrics'][key] for row in frames if row['metrics'][key] is not None])
                           for key in ('loop_ms', 'grab_ms', 'transfer_ms', 'sdk_fps', 'laboro_predict_ms',
                                       'yolo_and_surface_ms', 'diagnostics_ms')},
                  depth_valid_fraction=summarize([row['valid_fraction'] for row in qualities]),
                  spatial_depth_percentiles_m=ranges, sampled_alignment=dict(aligned=checked, valid_depth=eligible),
                  detections=sum(len(row['predictions']) for row in frames),
                  surfaces_observed=sum(p['surface']['xyz'] is not None for row in frames for p in row['predictions']),
                  reference_spots=comparisons, resources=resource_log, **FLAGS)
    if harvest is not None:
        from collections import defaultdict
        durations, calls = defaultdict(list), Counter()
        for row in frames:
            for model, timing in row['harvest']['model_timings'].items():
                if isinstance(timing, dict):
                    calls[model] += timing['calls']
                    if timing['calls']:
                        durations[model].append(timing['ms'])
        report['harvest_model_calls'] = dict(calls)
        report['harvest_model_ms_per_processed_frame'] = {key: summarize(values) for key, values in durations.items()}
        report['harvest_queue_reasons'] = dict(Counter(
            reason for row in frames for group in ('needs_reobservation', 'ignored')
            for item in row['harvest']['queue'][group] for reason in item['reasons']))
    write_json(directory/'frames.json', frames)
    write_json(directory/'spots.json', measurements)
    write_json(directory/'result.json', report)
    return 0 if count and depth_status == aligned_status == 'PASS' and not frame_errors else 1


def run_smoke(options, name, timeout):
    directory = RUNTIME/'smoke'/name
    if directory.resolve() != directory:
        raise ValueError('Redirected smoke path')
    directory.mkdir(parents=True)
    write_json(directory/'request.json', options)
    # Windows venv redirectors have a different PID. Put the actual interpreter under the timeout.
    environment = os.environ.copy()
    executable = sys.executable
    if sys.platform == 'win32' and sys.executable != sys._base_executable:
        executable = sys._base_executable
        environment['__PYVENV_LAUNCHER__'] = sys.executable
    command = [executable, '-u', '-m', 'harvest_ai.v5_rgbd.smoke', str(directory)]
    with (directory/'console.txt').open('xb') as console:
        try:
            result = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT, timeout=timeout,
                                    env=environment)
            state = 'COMPLETED' if result.returncode == 0 else 'FAILED'
        except subprocess.TimeoutExpired:
            state = 'TIMED_OUT'
    write_json(directory/'receipt.json', dict(state=state, timeout_s=timeout,
               camera_open='PASS' if (directory/'opened.json').exists()
               else 'UNKNOWN' if state == 'TIMED_OUT' else 'FAIL',
               result_available=(directory/'result.json').exists(), **FLAGS))
    print(f'{state} {directory}', flush=True)
    return 0 if state == 'COMPLETED' else 1


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    raise SystemExit(run_child(json.loads((folder/'request.json').read_bytes()), folder))
