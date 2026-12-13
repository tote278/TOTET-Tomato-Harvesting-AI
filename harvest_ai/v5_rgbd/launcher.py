"""Loopback launcher controls. A stale PID or port alone cannot authorize termination."""

import argparse
import json
import os
from pathlib import Path
import secrets
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import psutil

from .windows_camera import diagnostics, project_role

from .samples import RUNTIME, write_json


def startup_record(port):
    return RUNTIME/f'backend-{port}.json'


def publish_backend(port):
    process = psutil.Process()
    identity = dict(schema='totet.v521.backend', pid=process.pid, born=process.create_time(),
                    executable=process.exe(), port=port, instance=secrets.token_urlsafe(18),
                    root=str(Path(__file__).resolve().parents[2]))
    token = secrets.token_urlsafe(32)
    path = startup_record(port)
    temp = path.with_name(f'.backend-{identity["instance"]}.json')
    write_json(temp, dict(identity=identity, token=token))
    temp.replace(path)
    return identity, token


def clear_backend(identity):
    path = startup_record(identity['port'])
    try:
        if json.loads(path.read_bytes())['identity'] == identity:
            path.unlink()
    except (OSError, KeyError, ValueError):
        pass


def confirm_process(identity):
    root = Path(__file__).resolve().parents[2]
    try:
        if (not isinstance(identity, dict) or identity.get('schema') != 'totet.v521.backend'
                or Path(identity['root']).resolve() != root):
            return None
        process = psutil.Process(identity['pid'])
        if (process.create_time() != identity['born']
                or not os.path.samefile(process.exe(), identity['executable'])
                or not os.path.samefile(process.cwd(), root)
                or project_role(process.cmdline()) != 'serve'):
            return None
        return process
    except (KeyError, OSError, TypeError, ValueError, psutil.Error):
        return None


def local_request(port, route, *, token=None):
    request = Request(f'http://127.0.0.1:{port}{route}')
    if token:
        request = Request(request.full_url, data=b'', headers={'X-V5-Admin': token}, method='POST')
    with build_opener(ProxyHandler({})).open(request, timeout=2.5) as response:
        return json.load(response)


def stop_backend(port=8796, grace=16):
    listeners = [r for r in psutil.net_connections(kind='tcp')
                 if r.status == psutil.CONN_LISTEN and r.laddr.port == port]
    if not listeners:
        return 'ALREADY_STOPPED'
    try:
        saved = json.loads(startup_record(port).read_bytes())
        identity = saved['identity']
        process = confirm_process(identity)
        if (identity['port'] != port or not saved['token'] or not process
                or not any(r.pid == process.pid and r.laddr.ip == '127.0.0.1' for r in listeners)):
            return 'UNVERIFIED_LISTENER'
    except (OSError, KeyError, TypeError, ValueError, psutil.Error):
        return 'UNVERIFIED_LISTENER'
    try:
        children = process.children()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    worker = None
    try:
        live = local_request(port, '/api/system/identity')
    except (HTTPError, ValueError):
        return 'UNVERIFIED_LISTENER'
    except OSError:
        live = None
    if live is not None:
        if not isinstance(live, dict) or live.get('identity') != identity:
            return 'UNVERIFIED_LISTENER'
        worker = next((child for child in children if child.pid == live.get('worker_pid')), None)
        # A capture process can start between the child snapshot and the HTTP response.
        try:
            if worker is None and live.get('worker_pid'):
                child = psutil.Process(live['worker_pid'])
                if child.ppid() == process.pid and child.create_time() >= process.create_time():
                    worker = child
        except psutil.Error:
            worker = None
    try:
        local_request(port, '/api/system/shutdown', token=saved['token'])
    except (HTTPError, ValueError):
        return 'SHUTDOWN_REJECTED'
    except OSError:
        pass  # the verified listener may be hung, or may have exited during the request
    deadline = monotonic()+grace
    while monotonic() < deadline:
        if not process.is_running() and (worker is None or not worker.is_running()):
            return 'STOPPED'
        sleep(.1)
    survivor = confirm_process(identity)
    if survivor and survivor.pid == process.pid and survivor.create_time() == process.create_time():
        try:
            survivor.terminate()
            survivor.wait(3)
        except psutil.TimeoutExpired:
            return 'VERIFIED_BACKEND_TERMINATION_TIMEOUT'
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            return 'VERIFIED_BACKEND_TERMINATION_ACCESS_DENIED'
        # The worker observes the original parent's OS process sentinel and has its own exit limit.
        waiting = [worker] if worker else children
        if waiting and psutil.wait_procs(waiting, timeout=9)[1]:
            return 'BACKEND_TERMINATED_CHILD_EXIT_UNCONFIRMED'
        return 'VERIFIED_BACKEND_TERMINATED'
    return 'PROCESS_ALREADY_EXITED_OR_CHANGED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check')
    commands.add_parser('stop')
    verify = commands.add_parser('verify', help='Independent SDK open/grab/close, then reopen after each requested cycle')
    verify.add_argument('--cycles', type=int, default=5)
    verify.add_argument('--timeout', type=float, default=90)
    verify.add_argument('--try-high-speed', action='store_true')
    verify.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'check':
        print(json.dumps(diagnostics(), indent=2))
        return 0
    if args.command == 'stop':
        result = stop_backend()
        print(result, flush=True)
        return 0 if result in ('ALREADY_STOPPED', 'STOPPED', 'VERIFIED_BACKEND_TERMINATED') else 1
    if not 0 <= args.cycles <= 20 or not 1 <= args.timeout <= 180:
        parser.error('Expected 0–20 cycles and a 1–180 second timeout')
    from .capture_worker import independent_probe

    probes = []
    for _ in range(args.cycles+1):
        result = independent_probe(args.timeout, try_high_speed=args.try_high_speed)
        probes.append(result)
        if result['status'] != 'PASS':
            break
    passed = len(probes) == args.cycles+1 and all(p['status'] == 'PASS' for p in probes)
    receipt = dict(requested_release_cycles=args.cycles, independent_processes=probes,
                   physical_release='PASS' if passed and args.cycles else 'UNKNOWN',
                   status='PASS' if passed else 'BLOCKED_OR_FAILED')
    if args.output:
        write_json(args.output, receipt)
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
