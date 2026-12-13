"""Lease-driven ownership of a single isolated capture process."""

from datetime import datetime, timezone
import logging
from secrets import token_urlsafe
from threading import RLock
from time import monotonic

LEASE_SECONDS = 10.
OPEN_SECONDS = 120.
FRAME_SECONDS = 12.
STOP_SECONDS = 6.


def utc():
    return datetime.now(timezone.utc).isoformat()


class Leases:
    def __init__(self):
        self.entries = {}
        self.departures = set()

    def count(self, now):
        self.entries = {key: expiry for key, expiry in self.entries.items() if expiry > now}
        self.departures.intersection_update(self.entries)
        return len(self.entries)

    def create(self, now):
        if self.count(now) >= 32:
            raise PermissionError('Too many dashboard sessions')
        key = token_urlsafe(24)
        self.entries[key] = now+LEASE_SECONDS
        return key

    def require(self, key, now):
        self.count(now)
        if not isinstance(key, str) or key not in self.entries:
            raise PermissionError('Dashboard session expired')

    def renew(self, key, now):
        self.require(key, now)
        self.entries[key] = now+LEASE_SECONDS
        self.departures.discard(key)

    def leave(self, key):
        # The document stopped talking. Keep its original expiry so refresh/BFCache has a grace period.
        self.departures.add(key)


class CameraLifecycle:
    def __init__(self, create_worker, invalidate, *, on_frame=None, pipeline_mode='serial', depth_settings=None):
        self.lock = RLock()
        self.tabs = Leases()
        self.create_worker = create_worker
        self.invalidate = invalidate
        self.on_frame = on_frame
        self.worker = None
        self.state, self.detail = 'IDLE', ''
        self.last_open = self.last_close = None
        self.deadline = 0.
        self.release = 'NO_WORKER'
        self.closed = False
        self.had_sdk_object = False
        self.after_stop = 'RELEASED'
        self.restart_requested = False
        self.shutting_down = False
        self.terminated = False
        self.last_worker_pid = None
        self.pipeline_mode = pipeline_mode
        self.depth_settings = depth_settings
        self.depth_actual = None
        self.depth_revision = 0

    def create_session(self, now=None):
        with self.lock:
            if self.shutting_down:
                raise PermissionError('System shutting down')
            return self.tabs.create(monotonic() if now is None else now)

    def heartbeat(self, key, now=None):
        with self.lock:
            self.tabs.renew(key, monotonic() if now is None else now)

    def leave(self, key, now=None):
        with self.lock:
            self.tabs.require(key, monotonic() if now is None else now)
            self.tabs.leave(key)

    def require_session(self, key):
        with self.lock:
            self.tabs.require(key, monotonic())

    def _start(self, now):
        try:
            self.worker = self.create_worker()
        except (OSError, RuntimeError) as exc:
            self.state, self.detail = 'WORKER_START_ERROR', str(exc)
            return
        self.closed = self.terminated = False
        self.depth_actual = None
        self.had_sdk_object = False
        self.last_worker_pid = self.worker.pid
        self.state, self.detail, self.release = 'OPENING', '', 'WORKER_ACTIVE'
        self.deadline = now+OPEN_SECONDS
        self.worker.activate()

    def _stop(self, now, reason, after='RELEASED'):
        if self.worker is None:
            if after == 'RELEASED':
                self.state, self.detail = 'RELEASED', reason
            return
        if self.state == 'STOPPING':
            return
        self.state, self.detail, self.after_stop = 'STOPPING', reason, after
        self.deadline = now+STOP_SECONDS
        self.invalidate()
        self.worker.stop()

    def command(self, key, action, now=None, *, pipeline_mode=None):
        now = monotonic() if now is None else now
        with self.lock:
            self.tabs.require(key, now)
            if self.shutting_down:
                raise ValueError('System shutting down')
            if action in ('connect', 'reconnect'):
                if not self.worker:
                    self._start(now)
                elif action == 'reconnect':
                    self.restart_requested = True
                    self._stop(now, 'OPERATOR_RECONNECT')
            elif action == 'stop':
                self.restart_requested = False
                self._stop(now, 'OPERATOR_STOP')
                self.after_stop = 'RELEASED'
            elif action == 'shutdown':
                self.shutdown(now)
            elif action == 'set_pipeline':
                if self.worker is not None or pipeline_mode not in ('serial', 'latest'):
                    raise ValueError('Choose a valid pipeline while the camera is released')
                self.pipeline_mode = pipeline_mode
            else:
                raise ValueError('Unknown camera action')

    def shutdown(self, now=None):
        with self.lock:
            self.shutting_down = True
            self.restart_requested = False
            self._stop(monotonic() if now is None else now, 'SYSTEM_SHUTDOWN')
            self.after_stop = 'RELEASED'

    def apply_depth(self, key, settings, now=None):
        now = monotonic() if now is None else now
        with self.lock:
            self.tabs.require(key, now)
            if self.shutting_down or self.depth_settings is None:
                raise ValueError('Chưa thể áp dụng cấu hình depth')
            if settings == self.depth_settings:
                return
            reinitialize = self.depth_settings.init_fields() != settings.init_fields()
            self.depth_settings = settings
            self.depth_revision += 1
            if self.worker is None or self.state == 'STOPPING':
                return
            if reinitialize:
                self.restart_requested = True
                self.depth_actual = None
                self._stop(now, 'DEPTH_INIT_SETTINGS_CHANGED')
            else:
                self.worker.set_depth_runtime(settings, self.depth_revision)
                if self.depth_actual:
                    self.depth_actual = dict(self.depth_actual, sdk_runtime=None)
                self.invalidate()

    def message(self, worker, kind, now, payload=None):
        with self.lock:
            if worker is not self.worker:
                return
            if kind == 'opened':
                self.last_open = utc()
                self.depth_actual = payload.get('depth') if payload else None
            elif kind == 'closed':
                self.closed = bool(payload.get('cleanup_ok')) if payload is not None else True
                self.had_sdk_object = payload.get('sdk_object_created', True) if payload is not None else True
                if self.closed and self.had_sdk_object:
                    self.last_close = utc()
            elif kind == 'fault':
                self._stop(now, payload['detail'], payload['state'])
            elif kind == 'frame' and self.state in ('OPENING', 'STREAMING'):
                if self.depth_settings is not None:
                    depth = (payload[1].get('camera', {}).get('depth') if payload else None) or {}
                    if depth.get('runtime_token') != worker.depth_token:
                        return
                    self.depth_actual = depth
                self.state, self.detail = 'STREAMING', ''
                self.deadline = now+FRAME_SECONDS
                if self.on_frame and payload:
                    self.on_frame(*payload)

    def tick(self, now=None):
        now = monotonic() if now is None else now
        with self.lock:
            count = self.tabs.count(now)
            worker = self.worker
            if worker is None:
                return
            if not worker.alive() and worker.drained():
                stopping = self.state == 'STOPPING'
                self.release = ('WORKER_TERMINATED' if self.terminated else 'CLOSE_COMPLETED' if self.closed
                                else 'WORKER_EXITED_NO_CLOSE_ACK')
                if self.closed and not self.had_sdk_object:
                    self.release = 'NO_SDK_CAMERA'
                worker.dispose()
                self.worker = None
                self.depth_actual = None
                self.invalidate()
                if not stopping:
                    self.detail = 'CAPTURE_WORKER_EXITED'
                self.state = self.after_stop if stopping else 'WORKER_EXITED'
                logging.info('Capture worker %s ended, release=%s cause=%s',
                             self.last_worker_pid, self.release, self.detail)
                restart = self.restart_requested and count and not self.shutting_down
                self.restart_requested = False
                if restart:
                    self._start(now)
                return
            if not count:
                self.restart_requested = False
                self._stop(now, 'LAST_TAB_LEASE_EXPIRED')
            if self.state == 'STOPPING' and now >= self.deadline and worker.alive() and not self.terminated:
                self.terminated = True
                worker.force()
            elif self.state in ('OPENING', 'STREAMING') and now >= self.deadline:
                self._stop(now, 'OPEN_TIMEOUT' if self.state == 'OPENING' else 'FRAME_TIMEOUT', 'WORKER_TIMEOUT')

    def snapshot(self, now=None):
        with self.lock:
            return dict(state=self.state, detail=self.detail, sessions=self.tabs.count(monotonic() if now is None else now),
                        departing_sessions=len(self.tabs.departures),
                        worker_pid=self.worker.pid if self.worker else None, last_worker_pid=self.last_worker_pid,
                        last_open=self.last_open, last_close=self.last_close, release=self.release,
                        physical_release='UNVERIFIED_INDEPENDENT_SDK_GRAB_REQUIRED',
                        pipeline_mode=self.pipeline_mode,
                        depth_settings=self.depth_settings.payload() if self.depth_settings else None,
                        depth_actual=self.depth_actual,
                        shutting_down=self.shutting_down)
