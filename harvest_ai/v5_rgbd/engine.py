"""YOLO inference and snapshot processing with no training or mutable tracking state."""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2

from . import FLAGS
from .camera import utc_from_ns
from .geometry import box_in_source, diagnostics, surface

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / 'runs/detect/cherry_yolo11n/weights/best.pt'
DIGEST = '4945b1118ad3b9338a0d8ba39a1dc8771876fb5eb4fba38be67df95129c2999d'
CLASSES = {0: 'l_fully_ripened', 1: 'l_half_ripened', 2: 'l_green'}


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class Detector:
    def __init__(self, device):
        if sha256(WEIGHTS) != DIGEST:
            raise ValueError('Laboro checkpoint SHA-256 mismatch')
        environment = 'venv' if sys.prefix != sys.base_prefix else 'system'
        config_dir = Path(__file__).parent / 'runtime' / f'ultralytics-{environment}'
        os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
        import torch
        import ultralytics
        from ultralytics import YOLO

        self.device = ('0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        if self.device == '0' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable in this Python; use the project CUDA venv or --device cpu')
        self.model = YOLO(str(WEIGHTS), task='detect')
        if self.model.names != CLASSES:
            raise ValueError('Unexpected Laboro checkpoint classes')
        self.info = dict(sha256=DIGEST, checkpoint=str(WEIGHTS.relative_to(ROOT)), device=self.device,
                         torch=torch.__version__, torch_cuda=torch.version.cuda,
                         ultralytics=ultralytics.__version__, imgsz=640, conf=.25, iou=.70)

    def predict_rgb(self, rgb, image_id):
        start = perf_counter()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result, = self.model.predict(bgr, imgsz=640, conf=.25, iou=.70, device=self.device,
                                     verbose=False, save=False)
        source_shape = rgb.shape[:2]
        if tuple(result.orig_shape) != source_shape:
            raise ValueError('Detector source image shape differs from RGB frame')
        rows = result.boxes.data.detach().cpu().numpy()
        self.last_predict_ms = (perf_counter()-start)*1000
        boxes = [box_in_source(row[:4], result.orig_shape, source_shape) for row in rows]
        predictions = []
        for i, (row, box) in enumerate(zip(rows, boxes), 1):
            predictions.append(dict(prediction_id=f'{image_id}-{i}', bbox_xyxy=box,
                                    class_name=CLASSES[int(row[5])], confidence=float(row[4])))
        return predictions

    def predict(self, frame):
        predictions = self.predict_rgb(frame.rgb, frame.frame_id)
        boxes = [item['bbox_xyxy'] for item in predictions]
        for i, item in enumerate(predictions):
            item['surface'] = surface(frame, boxes[i], boxes[:i] + boxes[i+1:])
        return predictions


def telemetry():
    import psutil

    memory = psutil.virtual_memory()
    data = dict(gpus=[], cpu_percent=psutil.cpu_percent(),
                ram_used_mib=memory.used//(1024**2), ram_total_mib=memory.total//(1024**2),
                process_rss_mib=psutil.Process().memory_info().rss//(1024**2),
                sampled_utc=datetime.now(timezone.utc).isoformat())
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True, timeout=2, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for line in output.splitlines():
            name, driver, used, total, utilization = [cell.strip() for cell in line.rsplit(',', 4)]
            data['gpus'].append(dict(name=name, driver=driver, vram_used_mib=int(used), vram_total_mib=int(total),
                                     utilization_percent=int(utilization) if utilization.isdecimal() else None))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return data


def describe_frame(frame, camera, detector, resources, timing, harvest=None, revision=0):
    start = perf_counter()
    predictions = detector.predict(frame) if detector else []
    after_yolo = perf_counter()
    quality = diagnostics(frame)
    time_metrics = dict(timing, laboro_predict_ms=getattr(detector, 'last_predict_ms', None),
                        yolo_and_surface_ms=(after_yolo-start)*1000 if detector else None,
                        diagnostics_ms=(perf_counter()-after_yolo)*1000)
    metadata = dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns),
                    captured_utc=utc_from_ns(frame.timestamp_ns),
                    mat_timestamps_ns=[str(t) if t is not None else None for t in frame.mat_timestamps_ns],
                    camera=camera, metrics=time_metrics, depth_quality=quality, resources=resources,
                    detector=detector.info if detector else None, predictions=predictions,
                    physical_identity='UNVERIFIED', **FLAGS)
    if harvest is not None:
        metadata['harvest'] = harvest.analyze(frame, metadata, revision)
    if frame.right_timestamp_ns is not None:
        metadata['right_timestamp_ns'] = str(frame.right_timestamp_ns)
    time_metrics['inference_frame_ms'] = (perf_counter()-start)*1000
    time_metrics['loop_ms'] = (time_metrics['inference_frame_ms']
                              + (timing.get('grab_ms') or 0.) + (timing.get('transfer_ms') or 0.))
    return metadata


def process(zed, detector, resources, harvest=None, revision=0):
    frame, timing = zed.capture()
    metadata = describe_frame(frame, zed.metadata, detector, resources, timing, harvest, revision)
    return frame, metadata
