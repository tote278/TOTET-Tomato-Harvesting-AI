"""The managed child owns ZED and inference for the full capture lifetime."""

import logging
import multiprocessing as mp
import os
from queue import Empty, Queue
import signal
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from .camera import CaptureFault, Zed, windows_usb
from .depth_settings import DepthSettings
from .engine import Detector, describe_frame
from .realtime import LatestSlot, WindowRate
from .samples import RUNTIME
from .windows_camera import connection_state, hub_link


def capture_main(pipe, stop, revision, options, device, harvest, cnn, frame_limit, try_high_speed, config):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    done = Event()
    options = dict(options)
    depth_control = options.pop('_depth_control', None)
    stereo_control = options.pop('_stereo_control', None)
    parent = mp.parent_process()

    def watch_parent():
        parent.join()
        stop.value = 1
        if not done.wait(6):
            os._exit(71)

    if parent is not None:
        Thread(target=watch_parent, daemon=True).start()
    log_dir = RUNTIME/'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir/f'capture-{os.getpid()}-{uuid4().hex[:10]}.log').open('xb', buffering=0) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        logging.basicConfig(level=logging.INFO)
        camera = None
        try:
            usb = windows_usb()
            link = hub_link(usb)
            pipe.send(('usb', dict(usb, negotiated=link)))
            kind = connection_state(usb['video_present'], usb['sensor_present'], link['speed'], False, '')
            if kind in ('VIDEO_INTERFACE_MISSING', 'DISCONNECTED') or kind == 'USB_HIGH_SPEED' and not try_high_speed:
                raise CaptureFault(kind, link['speed'], 'preflight')
            if stop.value:
                return
            camera = Zed(**options)
            camera.__enter__()
            pipe.send(('opened', camera.metadata))
            detector = models = None
            if not frame_limit:
                detector = Detector(device)
                if harvest:
                    from .harvest_models import HarvestVision
                    models = HarvestVision(detector.device, cnn_compare=cnn)
            if not frame_limit and config == 'latest':
                stream_latest(camera, detector, models, pipe, stop, revision, depth_control, stereo_control)
                return
            rate = WindowRate()
            capture_rate = WindowRate()
            rejected = consecutive = 0
            for _ in range(frame_limit) if frame_limit else _stream(stop):
                if stop.value:
                    break
                started = monotonic()
                scene = revision.value
                try:
                    frame, timing, metadata = capture_configured(camera, depth_control, stereo_control)
                except CaptureFault as exc:
                    if exc.phase != 'bind' or stereo_control is None or not stereo_control.value:
                        raise
                    rejected += 1
                    consecutive += 1
                    logging.warning('Discarded unbound stereo capture: %s', exc)
                    if consecutive >= 3:
                        raise
                    continue
                consecutive = 0
                if rejected:
                    timing['binding_rejected'] = rejected
                timing['capture_fps'] = capture_rate.add(monotonic())
                if stereo_control is not None:
                    timing['capture_started_monotonic'] = started
                data = describe_frame(frame, metadata, detector, {}, timing, models, scene)
                now = monotonic()
                data['metrics'].update(pipeline_fps=rate.add(now), pipeline_mode='serial', dropped_before_inference=0,
                                       end_to_end_ms=(now-started)*1000)
                if not stop.value:
                    if frame_limit:
                        pipe.send(('probe_frame', dict(frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns),
                                                       width=frame.k.width, height=frame.k.height,
                                                       depth_valid_fraction=data['depth_quality']['valid_fraction'])))
                    else:
                        pipe.send(('frame', (frame, data)))
        except CaptureFault as exc:
            logging.warning('Camera state %s: %s', exc.state, exc)
            if not stop.value:
                pipe.send(('fault', dict(state=exc.state, detail=str(exc))))
        except (EOFError, BrokenPipeError):
            pass
        except Exception as exc:
            logging.exception('Capture worker stopped with an exception')
            if not stop.value:
                pipe.send(('fault', dict(state='CAPTURE_PIPELINE_ERROR', detail=str(exc))))
        finally:
            # Idempotent even when __enter__ failed. No second thread calls SDK close.
            try:
                if camera is not None:
                    camera.close()
                created = camera is not None and camera.sdk_object_created
                pipe.send(('closed', dict(cleanup_ok=not created or camera.cleanup_ok is True,
                                          sdk_object_created=created)))
            except (OSError, EOFError):
                pass
            finally:
                done.set()
                pipe.close()


def capture_configured(camera, depth_control, stereo_control=None):
    if depth_control is not None:
        camera.apply_depth_runtime(depth_control.value)
    if stereo_control is not None:
        camera.capture_stereo = bool(stereo_control.value)
    frame, timing = camera.capture()
    metadata = camera.metadata
    if stereo_control is not None and frame.right_rgb is not None:
        metadata = dict(metadata, stereo_calibration=camera.stereo_calibration)
    return frame, timing, metadata


def stream_latest(camera, detector, models, pipe, stop, revision, depth_control=None, stereo_control=None):
    slot = LatestSlot()
    failure = []
    capture_rate = WindowRate()
    rejected = consecutive = 0

    def infer():
        infer_rate = WindowRate()
        try:
            while not stop.value:
                item = slot.take()
                if item is None or stop.value:
                    break
                frame, timing, metadata, started, scene = item
                if scene != revision.value:
                    continue
                if depth_control is not None and metadata['depth']['runtime_token'] != depth_control.value:
                    continue
                data = describe_frame(frame, metadata, detector, {}, timing, models, scene)
                now = monotonic()
                data['metrics'].update(pipeline_fps=infer_rate.add(now), pipeline_mode='latest',
                                       dropped_before_inference=slot.overwritten, end_to_end_ms=(now-started)*1000)
                if not stop.value and scene == revision.value:
                    pipe.send(('frame', (frame, data)))
        except (BrokenPipeError, EOFError):
            stop.value = 1
        except Exception as exc:
            failure.append(exc)
            slot.close()

    consumer = Thread(target=infer, name='zed-frame-inference', daemon=True)
    consumer.start()
    try:
        while not stop.value and not failure:
            scene = revision.value
            started = monotonic()
            # Only this SDK owner thread grabs. The child thread receives detached CPU arrays.
            try:
                frame, timing, metadata = capture_configured(camera, depth_control, stereo_control)
            except CaptureFault as exc:
                if exc.phase != 'bind':
                    raise
                rejected += 1
                consecutive += 1
                logging.warning('Discarded unbound capture: %s', exc)
                if consecutive >= 3:
                    raise
                continue
            consecutive = 0
            timing['capture_fps'] = capture_rate.add(monotonic())
            if stereo_control is not None:
                timing['capture_started_monotonic'] = started
            timing['binding_rejected'] = rejected
            slot.put((frame, timing, metadata, started, scene))
    finally:
        slot.close()
        # The supervising process applies the existing shutdown deadline if inference hangs.
        consumer.join()
    if failure:
        raise failure[0]


def _stream(stop):
    while not stop.value:
        yield None


class ManagedWorker:
    def __init__(self, callback, options, device, *, harvest=False, cnn=False,
                 frame_limit=0, try_high_speed=False, target=capture_main, config=None, initial_revision=0,
                 depth_revision=None, stereo=False):
        context = mp.get_context('spawn')
        self.pipe, send = context.Pipe(duplex=False)
        self.flag = context.RawValue('b', 0)
        self.revision = context.RawValue('I', initial_revision)
        self.depth_control = None
        self.stereo_control = context.RawValue('b', 0) if stereo and target is capture_main else None
        if self.stereo_control is not None:
            options = dict(options, _stereo_control=self.stereo_control)
        if depth_revision is not None and target is capture_main:
            token = DepthSettings.parse(options['depth_settings']).runtime_token(depth_revision)
            self.depth_control = context.RawValue('I', token)
            options = dict(options, _depth_control=self.depth_control)
        self.callback = callback
        self.done = Event()
        self.process = context.Process(
            target=target, args=(send, self.flag, self.revision, options, device, harvest,
                                cnn, frame_limit, try_high_speed, config), name='TOTET-ZED2-capture', daemon=True)
        try:
            self.process.start()
        except BaseException:
            self.pipe.close()
            raise
        finally:
            send.close()
        self.pid = self.process.pid
        self.reader = Thread(target=self._read, name=f'zed-receiver-{self.pid}', daemon=True)

    def activate(self):
        self.reader.start()

    @property
    def depth_token(self):
        return None if self.depth_control is None else self.depth_control.value

    def set_depth_runtime(self, depth, revision):
        self.depth_control.value = depth.runtime_token(revision)

    def _read(self):
        try:
            while True:
                kind, data = self.pipe.recv()
                self.callback(self, kind, monotonic(), data)
        except (EOFError, OSError):
            pass
        finally:
            self.pipe.close()
            self.done.set()

    def alive(self):
        return self.process.is_alive()

    def drained(self):
        return self.done.is_set()

    def stop(self):
        self.flag.value = 1

    def force(self):
        if self.process.is_alive():
            self.process.terminate()

    def dispose(self):
        self.process.join(0)
        self.process.close()


def independent_probe(timeout, *, options=None, try_high_speed=False):
    inbox = Queue()
    job = ManagedWorker(lambda _, kind, now, data: inbox.put((kind, data)), options or {}, 'cpu',
                        frame_limit=1, try_high_speed=try_high_speed)
    job.activate()
    ended = monotonic()+timeout
    events = []
    try:
        while (job.alive() or not job.drained() or not inbox.empty()) and monotonic() < ended:
            try:
                kind, data = inbox.get(timeout=.1)
                events.append(dict(kind=kind, data=data))
            except Empty:
                continue
        timed_out = job.alive() or not job.drained()
        opened = any(e['kind'] == 'opened' for e in events)
        grabbed = any(e['kind'] == 'probe_frame' for e in events)
        acknowledged = any(e['kind'] == 'closed' and e['data']['cleanup_ok'] for e in events)
        completed = not timed_out and opened and grabbed and acknowledged
        return dict(pid=job.pid, opened=opened, grabbed=grabbed, close_ack=acknowledged,
                    timed_out=timed_out, status='PASS' if completed else 'BLOCKED_OR_FAILED', events=events)
    finally:
        if job.alive():
            job.stop()
            job.process.join(2)
        if job.alive():
            job.force()
            job.process.join(3)
        if not job.alive():
            job.reader.join(2)
            job.dispose()
