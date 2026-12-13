import pytest
from http.client import HTTPConnection
from json import dumps, loads
from threading import Thread
from time import monotonic, sleep

from harvest_ai.v5_rgbd.camera import Zed
from harvest_ai.v5_rgbd.capture_worker import ManagedWorker
from harvest_ai.v5_rgbd.lifecycle import CameraLifecycle, Leases
from harvest_ai.v5_rgbd.ownership import InstanceLock
from harvest_ai.v5_rgbd.windows_camera import decode_usb, connection_state


def test_last_tab_and_refresh_use_grace_with_distinct_leases():
    tabs = Leases()
    first = tabs.create(0.)
    second = tabs.create(1.)
    tabs.leave(first)
    assert tabs.count(2.) == 2
    refreshed = tabs.create(2.)
    tabs.renew(second, 9.)
    assert tabs.count(10.) == 2
    assert tabs.count(12.) == 1
    assert tabs.count(19.) == 0
    with pytest.raises(PermissionError):
        tabs.renew(refreshed, 20.)


class FakeWorker:
    pid = 42

    def __init__(self):
        self.running = True
        self.stops = self.kills = 0

    def alive(self):
        return self.running

    def activate(self):
        pass

    def drained(self):
        return True

    def stop(self):
        self.stops += 1

    def force(self):
        self.kills += 1
        self.running = False

    def dispose(self):
        assert not self.running


def test_worker_single_owner_force_timeout_and_explicit_stop():
    jobs = []
    lifecycle = CameraLifecycle(lambda: jobs.append(FakeWorker()) or jobs[-1], lambda: None)
    tab = lifecycle.create_session(0.)
    lifecycle.command(tab, 'connect', 0.)
    lifecycle.command(tab, 'connect', .1)
    assert len(jobs) == 1
    lifecycle.message(jobs[0], 'frame', 1.)
    assert lifecycle.snapshot(1.)['state'] == 'STREAMING'
    lifecycle.command(tab, 'stop', 2.)
    lifecycle.tick(2.)
    assert jobs[0].stops == 1
    lifecycle.tick(9.)
    assert jobs[0].kills == 1
    lifecycle.tick(9.1)
    assert lifecycle.snapshot(9.)['state'] == 'RELEASED'
    lifecycle.heartbeat(tab, 9.)
    lifecycle.tick(9.5)
    assert len(jobs) == 1


def test_multitab_expiry_then_reconnect_waits_for_exit():
    jobs = []
    lifecycle = CameraLifecycle(lambda: jobs.append(FakeWorker()) or jobs[-1], lambda: None)
    first = lifecycle.create_session(0.)
    other = lifecycle.create_session(0.)
    lifecycle.command(first, 'connect', 0.)
    lifecycle.heartbeat(other, 8.)
    lifecycle.tick(10.)
    assert jobs[0].stops == 0
    lifecycle.command(other, 'reconnect', 11.)
    lifecycle.tick(11.1)
    assert len(jobs) == 1 and jobs[0].stops == 1
    jobs[0].running = False
    lifecycle.message(jobs[0], 'closed', 12.)
    lifecycle.tick(12.)
    assert len(jobs) == 2
    lifecycle.tick(18.)
    assert jobs[1].stops == 1


def test_negotiated_usb_and_busy_are_distinct():
    assert decode_usb(2, 2) == 'HIGH_SPEED'       # capable only
    assert decode_usb(2, 3) == 'SUPER_SPEED'      # operating
    assert decode_usb(2, None) == 'UNKNOWN'
    assert connection_state(False, True, 'UNKNOWN', False, '') == 'VIDEO_INTERFACE_MISSING'
    assert connection_state(True, True, 'HIGH_SPEED', False, 'CAMERA_FAILED_TO_SETUP') == 'USB_HIGH_SPEED'
    assert connection_state(True, True, 'SUPER_SPEED', True, 'CAMERA_FAILED_TO_SETUP') == 'CAMERA_BUSY'
    assert connection_state(True, True, 'SUPER_SPEED', False, 'CAMERA_FAILED_TO_SETUP') == 'OPEN_ERROR'


def test_close_after_error_is_idempotent_and_frees_sdk_buffers():
    calls = []

    class BrokenCamera:
        def close(self):
            calls.append('close')
            raise RuntimeError('SDK close failed')

    class Mat:
        def free(self):
            calls.append('free')

    class Owner:
        def release(self):
            calls.append('release')

    camera = object.__new__(Zed)
    camera.camera = BrokenCamera()
    camera.owner = Owner()
    camera.image = Mat()
    camera.depth = Mat()
    camera.xyz = Mat()
    camera.close()
    camera.close()
    assert calls == ['close', 'free', 'free', 'free', 'release']
    assert camera.cleanup_ok is False


def test_probe_interrupt_requests_cooperative_close_before_force(monkeypatch):
    from types import SimpleNamespace
    from harvest_ai.v5_rgbd import capture_worker

    calls = []

    class ProbeWorker:
        pid = 100

        def __init__(self, *args, **kwargs):
            self.running = True
            self.process = SimpleNamespace(join=lambda timeout: calls.append('join'))
            self.reader = self.process

        def activate(self):
            pass

        def alive(self):
            return self.running

        def stop(self):
            calls.append('stop')
            self.running = False

        def force(self):
            calls.append('force')
            self.running = False

        def dispose(self):
            calls.append('dispose')

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(capture_worker, 'ManagedWorker', ProbeWorker)
    monkeypatch.setattr(capture_worker, 'Queue', lambda: SimpleNamespace(get=interrupt))
    with pytest.raises(KeyboardInterrupt):
        capture_worker.independent_probe(10)
    assert calls[0] == 'stop' and 'force' not in calls and calls[-1] == 'dispose'


def test_second_lock_is_rejected_even_on_same_thread():
    first, second = InstanceLock('capture'), InstanceLock('capture')
    assert first.acquire()
    try:
        assert not second.acquire()
    finally:
        first.release()
    assert second.acquire()
    second.release()


def fixture_worker(pipe, stop, revision, options, device, harvest, cnn, frame_limit, try_hs, config):
    """An isolated process fixture with no SDK calls."""
    try:
        if config == 'open_error':
            pipe.send(('fault', dict(state='OPEN_ERROR', detail='test half-open error')))
            return
        pipe.send(('opened', {}))
        pipe.send(('frame', None))
        if config == 'inference_error':
            raise RuntimeError('test inference error')
        if config == 'disconnect':
            pipe.send(('fault', dict(state='DISCONNECTED', detail='test USB unplugged')))
            return
        while config == 'hang' or not stop.value:
            sleep(.02)
    except RuntimeError as exc:
        pipe.send(('fault', dict(state='CAPTURE_PIPELINE_ERROR', detail=str(exc))))
    finally:
        pipe.send(('closed', dict(cleanup_ok=True, sdk_object_created=True)))
        pipe.close()


def until(lifecycle, predicate):
    deadline = monotonic()+8
    while monotonic() < deadline:
        lifecycle.tick()
        snapshot = lifecycle.snapshot()
        if predicate(snapshot):
            return snapshot
        sleep(.025)
    raise AssertionError(lifecycle.snapshot())


@pytest.mark.parametrize('case,expected', [
    ('open_error', 'OPEN_ERROR'), ('inference_error', 'CAPTURE_PIPELINE_ERROR'),
    ('disconnect', 'DISCONNECTED'), ('hang', 'RELEASED'),
])
def test_managed_process_faults_wait_for_exit_and_never_reconnect(case, expected):
    jobs = []

    def factory():
        job = ManagedWorker(controller.message, {}, 'cpu', target=fixture_worker, config=case)
        jobs.append(job)
        return job

    controller = CameraLifecycle(factory, lambda: None)
    key = controller.create_session()
    controller.command(key, 'connect')
    try:
        if case == 'hang':
            until(controller, lambda r: r['state'] == 'STREAMING')
            controller.command(key, 'stop')
            controller.tick(controller.deadline+.01)
        status = until(controller, lambda r: r['worker_pid'] is None)
        assert status['state'] == expected
        assert status['release'] == ('WORKER_TERMINATED' if case == 'hang' else 'CLOSE_COMPLETED')
        assert status['physical_release'].startswith('UNVERIFIED')
        controller.heartbeat(key)
        controller.tick()
        assert len(jobs) == 1
    finally:
        if controller.worker and controller.worker.alive():
            controller.worker.force()
            until(controller, lambda r: r['worker_pid'] is None)


def test_open_deadline_with_live_heartbeat_never_leaves_worker_running():
    from harvest_ai.v5_rgbd.lifecycle import OPEN_SECONDS, STOP_SECONDS

    worker = FakeWorker()
    lifecycle = CameraLifecycle(lambda: worker, lambda: None)
    key = lifecycle.create_session(0.)
    lifecycle.command(key, 'connect', 0.)
    for current in range(5, int(OPEN_SECONDS)+1, 5):
        lifecycle.heartbeat(key, current)
    lifecycle.tick(OPEN_SECONDS)
    assert lifecycle.snapshot(OPEN_SECONDS)['state'] == 'STOPPING'
    lifecycle.tick(OPEN_SECONDS+STOP_SECONDS+.1)
    lifecycle.tick(OPEN_SECONDS+STOP_SECONDS+.2)
    assert lifecycle.snapshot(OPEN_SECONDS+STOP_SECONDS+.2)['state'] == 'WORKER_TIMEOUT'


def test_mutations_require_local_token_and_registered_tab():
    from harvest_ai.v5_rgbd.server import Feed, make_server

    with make_server(0, Feed()) as server:
        server.lifecycle = CameraLifecycle(FakeWorker, lambda: None)
        host = f'127.0.0.1:{server.server_port}'
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            def post(path, value, *, token=None, origin=None):
                client = HTTPConnection(host, timeout=2)
                client.request('POST', path, dumps(value),
                               {'Content-Type': 'application/json',
                                'Origin': origin or 'http://'+host, 'X-V5-Token': token or server.token})
                response = client.getresponse()
                status, body = response.status, response.read()
                client.close()
                return status, loads(body) if body else None

            assert post('/api/camera', {'action': 'connect'})[0] == 403
            assert post('/api/session', {}, token='bogus')[0] == 403
            assert post('/api/session', {}, origin='http://example.invalid')[0] == 403
            status, session = post('/api/session', {})
            assert status == 201
            key = session['session_id']
            assert post('/api/heartbeat', {'session_id': key})[0] == 200
            assert post('/api/camera', {'action': 'connect', 'session_id': key})[0] == 202
            assert post('/api/session/leave', {'session_id': key, 'token': server.token})[0] == 204
        finally:
            server.shutdown()
            thread.join(3)


def test_stop_can_finish_verified_backend_when_http_is_hung(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from harvest_ai.v5_rgbd import launcher

    class Backend:
        pid = 12345
        running = True

        def is_running(self):
            return self.running

        def create_time(self):
            return 456.

        def children(self):
            return []

        def terminate(self):
            self.running = False

        def wait(self, timeout):
            assert not self.running and timeout == 3

    backend = Backend()
    receipt = tmp_path/'backend-8796.json'
    identity = dict(pid=backend.pid, port=8796)
    receipt.write_text(dumps(dict(identity=identity, token='launcher-token')), encoding='utf-8')
    listener = SimpleNamespace(status='LISTEN', pid=backend.pid,
                               laddr=SimpleNamespace(ip='127.0.0.1', port=8796))
    monkeypatch.setattr(launcher.psutil, 'net_connections', lambda **_: [listener])
    monkeypatch.setattr(launcher, 'startup_record', lambda port: receipt)
    monkeypatch.setattr(launcher, 'confirm_process', lambda value: backend if value == identity else None)
    requests = []

    def hung_http(port, path, *, token=None):
        requests.append((path, token))
        raise TimeoutError('hung HTTP')

    monkeypatch.setattr(launcher, 'local_request', hung_http)
    listener.pid += 1
    assert launcher.stop_backend(grace=0) == 'UNVERIFIED_LISTENER'
    assert requests == [] and backend.running
    listener.pid = backend.pid
    assert launcher.stop_backend(grace=0) == 'VERIFIED_BACKEND_TERMINATED'
    assert ('/api/system/shutdown', 'launcher-token') in requests
    assert not backend.running
