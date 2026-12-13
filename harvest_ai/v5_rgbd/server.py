"""Loopback dashboard serving exact-frame assets from a bounded memory store."""

from collections import OrderedDict
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
from threading import Event, Lock, Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from weakref import ref

import cv2
import numpy as np

from .capture_worker import ManagedWorker
from .depth_settings import BASELINE_DEPTH, NEAR_DEPTH, DepthSettings, DepthStore
from .engine import telemetry
from .geometry import aligned_points, inspect_pixel, valid_depth
from .harvest_review import TargetReview
from .lifecycle import CameraLifecycle, STOP_SECONDS
from .measurement import Series, export_measurement, measurement_config
from .samples import RUNTIME, save_sample, write_json
from .windows_camera import diagnostics

WEB = Path(__file__).parent/'web'
LIVE_MAX_AGE = 4
SELECTION_MAX_AGE = 120


class Feed:
    def __init__(self, *, source_kind='ZED2_LIVE', enable_harvest=False, event_root=RUNTIME/'harvest_events'):
        self.lock = Lock()
        self.frames = OrderedDict()
        self.held = OrderedDict()
        self.image_cache = OrderedDict()
        self.image_lock = Lock()
        self.state, self.detail = 'STARTING', ''
        self.last = 0.
        self.errors = {}
        self.resources = {}
        self.usb = {}
        self.source_kind = source_kind
        self.series = OrderedDict()
        self.active = None
        self.review = TargetReview() if enable_harvest else None
        self.event_root = event_root
        self.scene_revision = 0
        self.frame_generation = 0
        self.v62 = None
        self.stop = Event()

    def _live(self, now):
        return self.state == 'LIVE' and now-self.last <= LIVE_MAX_AGE

    def status(self):
        with self.lock:
            state = self.state
            if state == 'LIVE' and not self._live(monotonic()):
                state = 'STALLED'
                if self.active:
                    self.active.interrupt('FRAME_GAP')
                    self.active = None
                if self.review:
                    self.review.stop('FRAME_GAP')
            latest = next(reversed(self.frames), None) if state == 'LIVE' else None
            return dict(state=state, detail=self.detail, latest=latest, errors=dict(self.errors),
                        resources=self.resources, usb=self.usb, source_kind=self.source_kind,
                        reopen_attempts=0, reopen_limit=0,
                        harvest_enabled=self.review is not None, scene_revision=self.scene_revision,
                        harvest_review=self.review.status() if self.review else None,
                        v62_enabled=self.v62 is not None,
                        v62_stereo_ready=bool(self.v62 and latest and self.frames[latest][0][0].right_rgb is not None),
                        frame_generation=self.frame_generation)

    def put(self, frame, data):
        with self.lock:
            now = monotonic()
            harvest = data.get('harvest')
            if harvest and harvest['revision'] != self.scene_revision:
                return
            if self.active and not self._live(now):
                self.active.interrupt('FRAME_GAP')
                self.active = None
            if self.v62:
                data['scene_revision'] = self.scene_revision
            self.frames[frame.frame_id] = (frame, data), now
            if len(self.frames) > 8:
                self.frames.popitem(last=False)
            self.state, self.detail, self.last = 'LIVE', '', now
            if self.review and harvest:
                self.review.watch(frame, data)
            if self.active:
                self.active.check_deadline(now)
                self.active.consume(frame, data)
                if self.active.state != 'COLLECTING':
                    self.active = None

    def lookup(self, frame_id, *, hold=False):
        with self.lock:
            current = self.frames.get(frame_id) if self._live(monotonic()) else None
            item = current if hold else current or self.held.get(frame_id)
            if item is None:
                raise KeyError('Frame đã rời bộ nhớ')
            if hold:
                self.held[frame_id] = item
                self.held.move_to_end(frame_id)
                if len(self.held) > 4:
                    self.held.popitem(last=False)
            return item[0]

    def frame_image(self, frame, view):
        if view != 'rgb.jpg':
            return image_bytes(frame, view)
        with self.image_lock:
            entry = self.image_cache.get(frame.frame_id)
            if entry is not None and entry[0]() is frame:
                self.image_cache.move_to_end(frame.frame_id)
                return entry[1]
            payload = image_bytes(frame, view)
            self.image_cache[frame.frame_id] = (ref(frame), payload)
            self.image_cache.move_to_end(frame.frame_id)
            if len(self.image_cache) > 8:
                self.image_cache.popitem(last=False)
            return payload

    def failure(self, text, *, state):
        with self.lock:
            self.errors[text] = self.errors.get(text, 0)+1
            self.state, self.detail = state, text
            self.frames.clear()
            self.frame_generation += 1
            if self.active:
                self.active.interrupt(state)
                self.active = None
            if self.review:
                self.review.stop(state)

    def record_usb(self, usb):
        with self.lock:
            self.usb = usb

    def release_frames(self):
        with self.lock:
            self.frames.clear()
            self.held.clear()
            self.frame_generation += 1
            self.state = 'IDLE'
            if self.active:
                self.active.interrupt('CAMERA_RELEASE')
                self.active = None
            for series in self.series.values():
                # Keep completed measurements exportable from their single retained research sample.
                # Their sample is a CPU copy and does not hold any SDK resources.
                series.interrupt('CAMERA_RELEASE')
            if self.review:
                self.review.stop('CAMERA_RELEASE')
        with self.image_lock:
            self.image_cache.clear()

    def v62_action(self, lease, payload, current_lease):
        if self.v62 is None:
            raise ValueError('Active Vision is unavailable on this dashboard')
        with self.lock:
            generation = self.frame_generation

        def check_generation():
            current_lease()
            with self.lock:
                if generation != self.frame_generation or not self._live(monotonic()):
                    raise ValueError('Camera stream changed or stopped. Enable V6.2 on the new stream')

        def select_frame(frame_id):
            if not isinstance(frame_id, str):
                raise ValueError('Freeze a fresh camera frame')
            check_generation()
            with self.lock:
                item = self.frames.get(frame_id) or self.held.get(frame_id)
                if item is None or monotonic() - item[1] > SELECTION_MAX_AGE:
                    raise KeyError('Study frame is no longer available')
                frame, data = item[0]
                capture_started = data.get('metrics', {}).get('capture_started_monotonic', item[1])
                return frame, data, capture_started

        return self.v62.action(lease, generation, payload, self.source_kind, select_frame, check_generation)

    def begin_series(self, frame_id, payload):
        with self.lock:
            now = monotonic()
            if self.source_kind != 'ZED2_LIVE' or not self._live(now):
                raise ValueError('New measurements require a live ZED 2 feed')
            if self.active:
                self.active.check_deadline(now)
                if self.active.state == 'COLLECTING':
                    raise ValueError('A series is already collecting')
                self.active = None
            if payload.get('stationary') is not True:
                raise ValueError('Confirm camera and target are stationary')
            item = self.held.get(frame_id) or self.frames.get(frame_id)
            (latest, latest_meta), _ = next(reversed(self.frames.values()))
            if item is None or now-item[1] > SELECTION_MAX_AGE:
                raise KeyError('Measurement anchor expired')
            (anchor, metadata), _ = item
            if metadata['camera']['session_id'] != latest_meta['camera']['session_id']:
                raise KeyError('Measurement anchor belongs to an earlier camera session')
            config = measurement_config(anchor, payload)
            if config['target'] == 'fruit' and not any(p['bbox_xyxy'] == config['selection']
                                                       for p in metadata['predictions']):
                raise ValueError('Select a YOLO box in the anchor frame')
            series = Series(config, anchor, metadata, now, after_ns=latest.timestamp_ns)
            self.series[series.id] = self.active = series
            if len(self.series) > 4:
                self.series.popitem(last=False)
            return series.result()

    def get_series(self, series_id, *, for_export=False):
        with self.lock:
            series = self.series[series_id]
            series.check_deadline(monotonic())
            if for_export and (series.state == 'COLLECTING' or series.sample is None):
                raise ValueError('Complete or interrupted series with captured frames required')
            return series.result(), series.sample

    def harvest_action(self, payload):
        with self.lock:
            if not self.review or self.source_kind != 'ZED2_LIVE':
                raise ValueError('Điều khiển phiên review yêu cầu camera trực tiếp và --harvest')
            action = payload.get('action')
            if action == 'stop':
                if payload.get('episode_id') != self.review.status().get('episode_id') or self.review.core is None:
                    raise ValueError('Episode đã đổi')
                value = self.review.stop('OPERATOR_STOP')
            elif action == 'export':
                item = self.frames.get(payload['frame_id']) or self.held.get(payload['frame_id'])
                if item is None:
                    raise KeyError('Frame review đã rời bộ nhớ')
                (frame, metadata), _ = item
                root = self.event_root.parent/'harvest_reviews'
                return dict(directory=str(self.review.export(frame, metadata, payload, root=root)))
            else:
                now = monotonic()
                if not self._live(now):
                    raise ValueError('Yêu cầu frame trực tiếp mới')
                frame_id = payload['frame_id']
                item = self.frames.get(frame_id) or self.held.get(frame_id)
                if item is None or now-item[1] > SELECTION_MAX_AGE:
                    raise KeyError('Frame review hết hạn')
                (frame, metadata), _ = item
                if (not metadata.get('harvest') or metadata['harvest']['revision'] != self.scene_revision
                        or metadata['camera']['session_id'] != next(reversed(self.frames.values()))[0][1]['camera']['session_id']):
                    raise KeyError('Frame khác phiên camera hoặc lần làm mới cảnh')
                if action in ('lock', 'confirm', 'remove') and now-item[1] > 10:
                    raise KeyError('Cần chọn frame mới hơn để thao tác')
                if action == 'lock':
                    value = self.review.lock(frame, metadata, payload.get('prediction_id'))
                elif action == 'confirm':
                    value = self.review.confirm(frame, metadata, payload.get('prediction_id'), payload.get('episode_id'),
                                                payload.get('note'), payload.get('same_fruit'), payload.get('visually_ripe'))
                elif action == 'remove':
                    value = self.review.remove(payload.get('episode_id'), payload.get('stated_removed'))
                    self.scene_revision += 1
                    self.frame_generation += 1
                    self.frames.clear()
                    self.held.clear()
                    self.state = 'STARTING'
                    if self.active:
                        self.active.interrupt('SCENE_REFRESH')
                        self.active = None
                else:
                    raise ValueError('Thao tác review không hợp lệ')
            self.event_root.mkdir(parents=True, exist_ok=True)
            write_json(self.event_root/f'{uuid4().hex}.json',
                       dict(action=action, frame_id=payload['frame_id'], scene_revision=self.scene_revision, result=value))
            return value


def sample_resources(feed):
    while not feed.stop.is_set():
        feed.resources = telemetry()
        feed.stop.wait(1.5)


def image_bytes(frame, view):
    if view == 'rgb.jpg':
        buffer = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode('.jpg', buffer, [cv2.IMWRITE_JPEG_QUALITY, 88])
    else:
        valid = valid_depth(frame.depth, frame.k)
        upper = frame.k.maximum_m
        lower = frame.k.minimum_m
        scale = np.zeros(frame.depth.shape, np.uint8)
        scale[valid] = np.rint(255 * (1-(frame.depth[valid]-lower)/(upper-lower))).astype(np.uint8)
        buffer = cv2.applyColorMap(scale, cv2.COLORMAP_TURBO)
        buffer[~valid] = (16, 14, 13)
        ok, encoded = cv2.imencode('.png', buffer)
    if not ok:
        raise ValueError('Image encode failed')
    return encoded.tobytes()


def cloud_bytes(frame):
    stride = max(2, int(np.ceil(np.sqrt(frame.depth.size / 14000))))
    depth = frame.depth[::stride, ::stride]
    xyz = frame.xyz[::stride, ::stride]
    y, x = np.ogrid[:frame.k.height:stride, :frame.k.width:stride]
    valid, _ = aligned_points(depth, xyz, x, y, frame.k)
    return np.column_stack((xyz[valid], frame.rgb[::stride, ::stride][valid])).astype('<f4').tobytes()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(4)

    def log_message(self, fmt, *args):
        if args and str(args[0]).startswith(('GET /api/status', 'GET /api/frame', 'POST /api/heartbeat')):
            return
        logging.info(fmt, *args)

    @property
    def origin(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    def reply(self, status, body, mime='application/json; charset=utf-8', frame_id=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'")
        if frame_id:
            self.send_header('X-Frame-ID', frame_id)
        self.end_headers()
        self.wfile.write(body)

    def check_host(self):
        if self.headers.get('Host') != self.origin.removeprefix('http://'):
            raise PermissionError('Direct loopback host required')

    def do_GET(self):
        try:
            self.check_host()
            route = urlsplit(self.path)
            files = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
                     '/measurement.js': ('measurement.js', 'text/javascript'),
                     '/harvest.js': ('harvest.js', 'text/javascript'),
                     '/v62-live.js': ('v62-live.js', 'text/javascript'),
                     '/adaptive-overlay.js': ('adaptive-overlay.js', 'text/javascript'),
                     '/camera-control.js': ('camera-control.js', 'text/javascript'),
                     '/depth-settings.js': ('depth-settings.js', 'text/javascript'),
                     '/style.css': ('style.css', 'text/css')}
            if route.path in files and not route.query:
                name, mime = files[route.path]
                return self.reply(200, (WEB/name).read_bytes(), mime+'; charset=utf-8')
            if route.path == '/favicon.ico' and not route.query:
                return self.reply(204, b'', 'image/x-icon')
            if route.path == '/api/status' and not route.query:
                data = self.server.feed.status()
                data['token'] = self.server.token
                if self.server.lifecycle:
                    camera = self.server.lifecycle.snapshot()
                    data.update(camera_control=camera, backend_pid=os.getpid(), conflict_check=self.server.conflict_check)
                    if camera['depth_settings'] is not None:
                        data['depth_presets'] = dict(baseline=BASELINE_DEPTH.payload(), near=NEAR_DEPTH.payload())
                    if camera['state'] != 'STREAMING':
                        data.update(state=camera['state'], detail=camera['detail'], latest=None)
                return self.reply(200, data)
            if route.path == '/api/system/identity' and not route.query and self.server.lifecycle:
                return self.reply(200, dict(identity=self.server.identity,
                                            worker_pid=self.server.lifecycle.snapshot()['worker_pid']))
            if route.path.startswith('/api/measure/') and not route.query:
                series_id = route.path.removeprefix('/api/measure/')
                value, _ = self.server.feed.get_series(series_id)
                return self.reply(200, value)
            prefix = '/api/frame/'
            if not route.path.startswith(prefix):
                return self.reply(404, {'error': 'Unknown route'})
            frame_id, view = route.path[len(prefix):].split('/', 1)
            frame, data = self.server.feed.lookup(frame_id)
            if view == 'pixel':
                args = parse_qs(route.query, strict_parsing=True)
                if set(args) != {'u', 'v'} or any(len(v) != 1 for v in args.values()):
                    raise ValueError('One u and v required')
                result = inspect_pixel(frame, int(args['u'][0]), int(args['v'][0]))
                return self.reply(200, result, frame_id=frame_id)
            if not route.query:
                if view == 'meta':
                    return self.reply(200, data, frame_id=frame_id)
                if view in ('rgb.jpg', 'depth.png'):
                    mime = 'image/jpeg' if view == 'rgb.jpg' else 'image/png'
                    return self.reply(200, self.server.feed.frame_image(frame, view), mime, frame_id=frame_id)
                if view == 'cloud':
                    return self.reply(200, cloud_bytes(frame), 'application/octet-stream', frame_id=frame_id)
            self.reply(404, {'error': 'Unknown frame asset'})
        except PermissionError as exc:
            self.reply(403, {'error': str(exc)})
        except KeyError as exc:
            self.reply(410, {'error': str(exc)})
        except ValueError as exc:
            self.reply(400, {'error': str(exc)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_POST(self):
        try:
            self.check_host()
            if self.path == '/api/system/shutdown' and self.server.lifecycle:
                if not hmac.compare_digest(self.headers.get('X-V5-Admin', ''), self.server.admin_token):
                    raise PermissionError('Local launcher credential required')
                self.server.lifecycle.shutdown()
                return self.reply(202, dict(state='STOPPING'))
            if self.headers.get('Origin') != self.origin:
                raise PermissionError('Local origin required')
            if self.headers.get('Transfer-Encoding') or self.headers.get_content_type() != 'application/json':
                raise ValueError('Expected fixed-length JSON')
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= (4096 if self.path in ('/api/harvest', '/api/v62') else 512):
                raise ValueError('Invalid body size')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON object')
            supplied = data.get('token') if self.path == '/api/session/leave' else self.headers.get('X-V5-Token', '')
            if not isinstance(supplied, str) or not hmac.compare_digest(supplied, self.server.token):
                raise PermissionError('Local session token required')
            camera = self.server.lifecycle
            if camera:
                if self.path == '/api/session':
                    return self.reply(201, dict(session_id=camera.create_session()))
                session_id = data.get('session_id')
                if self.path == '/api/heartbeat':
                    camera.heartbeat(session_id)
                    return self.reply(200, dict(lease='OK'))
                if self.path == '/api/session/leave':
                    camera.leave(session_id)
                    return self.reply(204, b'')
                camera.require_session(session_id)
                if self.path == '/api/camera':
                    action = data.get('action')
                    if action == 'check':
                        self.server.check_conflicts()
                    else:
                        camera.command(session_id, action, pipeline_mode=data.get('pipeline_mode'))
                    return self.reply(202, camera.snapshot())
                if self.path == '/api/depth':
                    settings = DepthSettings.parse(data.get('settings'))
                    if data.get('action') == 'apply':
                        camera.apply_depth(session_id, settings)
                        return self.reply(202, camera.snapshot())
                    if data.get('action') == 'save' and self.server.depth_store is not None:
                        self.server.depth_store.save(settings)
                        return self.reply(200, dict(saved=settings.payload()))
                    raise ValueError('Unknown depth settings action')
            if self.path == '/api/v62':
                session_id = data.get('session_id')
                try:
                    value = self.server.feed.v62_action(
                        session_id, data, lambda: camera.require_session(session_id) if camera else None)
                except RuntimeError as exc:
                    logging.exception('V6.2 research inference failed')
                    return self.reply(503, {'error': str(exc)})
                return self.reply(200, value)
            if self.path == '/api/measure/export' and type(data.get('series_id')) is str:
                value, sample = self.server.feed.get_series(data['series_id'], for_export=True)
                folder = export_measurement(value, sample)
                return self.reply(201, dict(directory=str(folder), series_id=value['series_id']))
            if type(data.get('frame_id')) is not str:
                raise ValueError('Missing frame ID')
            frame_id = data['frame_id']
            if self.path == '/api/harvest':
                value = self.server.feed.harvest_action(data)
                return self.reply(200, value, frame_id=frame_id)
            if self.path == '/api/measure':
                value = self.server.feed.begin_series(frame_id, data)
                return self.reply(201, value, frame_id=frame_id)
            if self.path == '/api/hold':
                self.server.feed.lookup(frame_id, hold=True)
                return self.reply(200, {'frame_id': frame_id}, frame_id=frame_id)
            if self.path == '/api/save' and type(data.get('cloud')) is bool:
                frame, metadata = self.server.feed.lookup(frame_id)
                path = save_sample(frame, metadata, point_cloud=data['cloud'])
                return self.reply(201, dict(frame_id=frame_id, directory=str(path)), frame_id=frame_id)
            raise ValueError('Unknown write operation')
        except PermissionError as exc:
            self.reply(403, {'error': str(exc)})
        except KeyError as exc:
            self.reply(410, {'error': str(exc)})
        except FileExistsError as exc:
            self.reply(409, {'error': str(exc)})
        except (ValueError, OSError) as exc:
            self.reply(400, {'error': str(exc)})
        finally:
            self.close_connection = True


def make_server(port, feed):
    return DashboardServer(('127.0.0.1', port), feed)


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address, feed):
        super().__init__(address, Handler)
        self.feed, self.token = feed, secrets.token_urlsafe(32)
        self.lifecycle = None
        self.depth_store = None
        self.conflict_check = dict(status='NOT_RUN')
        self.conflict_lock = Lock()

    def check_conflicts(self):
        with self.conflict_lock:
            if self.conflict_check['status'] == 'CHECKING':
                return
            self.conflict_check = dict(status='CHECKING')

        def query():
            try:
                result = diagnostics(self.server_port)
                self.feed.record_usb(dict(result['usb'], negotiated=result['link']))
                result = dict(status='COMPLETED', finding=result['finding'], utc=result['utc'],
                              matches=result['candidates_with_video_handle'], handles=result['handles'])
            except Exception as exc:
                result = dict(status='FAILED', detail=str(exc))
            with self.conflict_lock:
                self.conflict_check = result

        Thread(target=query, daemon=True).start()


def run_server(options, device, port, *, enable_harvest=False, cnn_compare=False, pipeline_mode='serial', enable_v62=False):
    from .launcher import publish_backend, clear_backend
    from .ownership import InstanceLock

    instance = InstanceLock('backend')
    if not instance.acquire():
        print('A TOTET dashboard already owns the backend lock. No second server was started.', flush=True)
        return 0
    try:
        return _serve(options, device, port, enable_harvest, cnn_compare, pipeline_mode, publish_backend,
                      clear_backend, enable_v62=enable_v62)
    finally:
        instance.release()


def _serve(options, device, port, enable_harvest, cnn_compare, pipeline_mode, publish_backend, clear_backend,
           *, enable_v62=False):
    directory = RUNTIME/'logs'
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(directory/f'dashboard-{uuid4().hex}.log',
                                                      mode='x', encoding='utf-8'), logging.StreamHandler()])
    feed = Feed(enable_harvest=enable_harvest)
    if enable_v62:
        from .live_v62 import LiveStudy
        feed.v62 = LiveStudy(device)
    options = dict(options)
    store = DepthStore(RUNTIME/'depth-settings.json')
    overrides = options.pop('depth_settings', None) or {}
    for key, target in (('depth_mode','mode'), ('minimum_m','minimum_m'), ('maximum_m','maximum_m')):
        if key in options:
            overrides = dict(overrides, **{target: options.pop(key)})
    initial_depth = DepthSettings.parse(store.load(BASELINE_DEPTH).payload() | overrides)
    try:
        server = make_server(port, feed)
    except OSError as exc:
        print(f'Cannot bind dashboard port {port}: {exc}', flush=True)
        try:
            from .windows_camera import process_snapshot
            print(json.dumps(process_snapshot(port)['listeners']), flush=True)
        except Exception:
            logging.exception('Could not read listener PID')
        return 1
    with server:
        def on_frame(frame, data):
            data['resources'] = feed.resources
            feed.put(frame, data)

        def message(worker, kind, now, data):
            if kind == 'usb':
                feed.record_usb(data)
            else:
                lifecycle.message(worker, kind, now, data)

        lifecycle = CameraLifecycle(
            lambda: ManagedWorker(message, dict(options, depth_settings=lifecycle.depth_settings.payload()), device,
                                  harvest=enable_harvest, cnn=cnn_compare, config=lifecycle.pipeline_mode,
                                  initial_revision=feed.scene_revision, depth_revision=lifecycle.depth_revision,
                                  stereo=enable_v62),
            feed.release_frames, on_frame=on_frame, pipeline_mode=pipeline_mode, depth_settings=initial_depth)
        server.lifecycle = lifecycle
        server.depth_store = store
        server.identity, server.admin_token = publish_backend(server.server_port)
        resources = Thread(target=sample_resources, args=(feed,), daemon=True)
        resources.start()
        server.check_conflicts()
        server.timeout = .25
        print(f'ZED 2 RGB-D: http://127.0.0.1:{port}/', flush=True)
        try:
            while not lifecycle.shutting_down:
                server.handle_request()
                lifecycle.tick()
                with lifecycle.lock:
                    if lifecycle.worker:
                        lifecycle.worker.revision.value = feed.scene_revision
                        stereo = lifecycle.worker.stereo_control
                        if stereo is not None:
                            study = feed.v62
                            if study.owner is not None and study.owner not in lifecycle.tabs.entries:
                                if study.lock.acquire(blocking=False):
                                    try:
                                        if study.owner not in lifecycle.tabs.entries:
                                            study.release()
                                    finally:
                                        study.lock.release()
                            stereo.value = int(study.generation == feed.frame_generation
                                               and study.owner in lifecycle.tabs.entries
                                               and lifecycle.state in ('OPENING', 'STREAMING'))
        except KeyboardInterrupt:
            pass
        finally:
            try:
                lifecycle.shutdown()
                deadline = monotonic()+STOP_SECONDS+4
                while lifecycle.worker and monotonic() < deadline:
                    lifecycle.tick()
                    sleep(.05)
                if lifecycle.worker and lifecycle.worker.alive():
                    lifecycle.worker.force()  # only the original process handle
            finally:
                feed.stop.set()
                resources.join(timeout=3)
                clear_backend(server.identity)
    return 0
