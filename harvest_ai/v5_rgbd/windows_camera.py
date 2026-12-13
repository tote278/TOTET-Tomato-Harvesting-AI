"""Read-only USB link and process diagnostics. Windows-specific details stay here."""

import ctypes as c
from datetime import datetime, timezone
import json
import re
import struct
import subprocess
import sys

import psutil

# IOCTL_USB_GET_NODE_CONNECTION_INFORMATION_EX / _EX_V2, usbioctl.h.
USB_EX, USB_EX_V2 = 0x220448, 0x22045C
HUB_GUID = '{f18a0e88-c30c-11d0-8815-00a0c906bed8}'


def decode_usb(enum_speed, flags):
    if flags is not None and flags & 4:
        return 'SUPER_SPEED_PLUS'
    if flags is not None and flags & 1:
        return 'SUPER_SPEED'
    if enum_speed == 2 and flags is None:
        return 'UNKNOWN'
    return {0: 'LOW_SPEED', 1: 'FULL_SPEED', 2: 'HIGH_SPEED', 3: 'SUPER_SPEED',
            4: 'SUPER_SPEED_PLUS'}.get(enum_speed, 'UNKNOWN')


def connection_state(video, sensor, speed, busy, code):
    if video is False:
        return 'VIDEO_INTERFACE_MISSING' if sensor else 'DISCONNECTED'
    if busy:
        return 'CAMERA_BUSY'
    if speed in ('HIGH_SPEED', 'FULL_SPEED', 'LOW_SPEED'):
        return 'USB_HIGH_SPEED'
    return 'OPEN_ERROR' if code else 'AVAILABLE_UNOPENED'


def hub_link(usb):
    out = dict(speed='UNKNOWN', method='Windows USB hub IOCTL EX/EX_V2', video_links=[])
    if sys.platform != 'win32' or not usb['video_present']:
        return out
    try:
        reply = subprocess.check_output(
            ['pnputil', '/enum-interfaces', '/enabled', '/class', HUB_GUID], timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW).decode('oem', errors='replace')
    except (OSError, subprocess.SubprocessError):
        return out
    hubs = dict((instance.upper(), path) for path, instance in re.findall(
        r'Interface Path:\s*(\S+)[\s\S]*?Device Instance ID:\s*(\S+)', reply, re.I))
    for row in usb['devices']:
        if not re.match(r'^USB\\VID_2B03&PID_F780\\', row['id'], re.I):
            continue
        parent, port = row['parent'], row['port']
        if not parent or not port or parent.upper() not in hubs:
            continue
        result = _query_hub(hubs[parent.upper()], int(port))
        out['video_links'].append(dict(instance=row['id'], hub=parent, port=port, **result))
    if len(out['video_links']) == 1:
        out['speed'] = out['video_links'][0]['speed']
    return out


def _query_hub(path, port):
    from ctypes import wintypes as w

    kernel = c.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    ioctl = kernel.DeviceIoControl
    ioctl.argtypes = [w.HANDLE, w.DWORD, c.c_void_p, w.DWORD, c.c_void_p, w.DWORD,
                     c.POINTER(w.DWORD), c.c_void_p]
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = create(path, 0xC0000000, 3, None, 3, 0, None)
    if handle == c.c_void_p(-1).value:
        return dict(speed='UNKNOWN', winerror=c.get_last_error())
    try:
        info = c.create_string_buffer(1024)
        struct.pack_into('<I', info, 0, port)
        size = w.DWORD()
        if not ioctl(handle, USB_EX, info, len(info), info, len(info), c.byref(size), None):
            return dict(speed='UNKNOWN', winerror=c.get_last_error())
        vendor, product = struct.unpack_from('<HH', info, 12)
        if size.value < 24 or (vendor, product) != (0x2B03, 0xF780):
            return dict(speed='UNKNOWN', error='USB port VID/PID mismatch', vendor=vendor, product=product)
        enum_speed = info.raw[23]
        flags = None
        info2 = c.create_string_buffer(struct.pack('<IIII', port, 16, 6, 0), 16)
        if ioctl(handle, USB_EX_V2, info2, 16, info2, 16, c.byref(size), None) and size.value >= 16:
            flags = struct.unpack_from('<I', info2, 12)[0]
        return dict(speed=decode_usb(enum_speed, flags), vendor=vendor, product=product,
                    enum_speed=enum_speed, flags=flags)
    finally:
        kernel.CloseHandle(handle)


def project_role(command):
    if not command:
        return None
    for i in range(len(command)-2):
        if command[i:i+2] == ['-m', 'harvest_ai.v5_rgbd']:
            return command[i+2]
    if any('browser_qa_v52' in part for part in command[:5]):
        return 'browser_replay'
    return None


def process_snapshot(port=8796):
    listeners = [dict(pid=row.pid, address=row.laddr.ip, port=row.laddr.port)
                 for row in psutil.net_connections(kind='tcp') if row.status == psutil.CONN_LISTEN
                 and row.laddr.port in (port, 8765)]
    listener_pids = {row['pid'] for row in listeners}
    try:
        services = [dict(name=service.name(), pid=service.pid(), status=service.status())
                    for service in psutil.win_service_iter() if service.name().lower().startswith('frameserver')]
    except (AttributeError, OSError, psutil.Error):
        services = []
    relevant = listener_pids | {s['pid'] for s in services} | {23292, 9080, 32092, 28472, 33308, 32500}
    processes = []
    for process in psutil.process_iter(['name', 'pid', 'ppid', 'create_time', 'exe', 'cmdline']):
        row = process.info
        name = (row['name'] or '').lower()
        if row['pid'] not in relevant and not re.search(r'python|zed|camera|msedge|chrome|firefox|brave', name):
            continue
        cmd = row['cmdline'] or []
        role = project_role(cmd)
        # Keep full project/known-port command lines. Ordinary browser URLs and environment tokens stay private.
        summary = cmd if role and role != 'browser_replay' or row['pid'] in listener_pids and 'uvicorn' in cmd else cmd[:1]
        processes.append(dict(pid=row['pid'], parent_pid=row['ppid'], name=row['name'], executable=row['exe'],
                              started=row['create_time'], project_role=role, command=summary))
    return dict(processes=processes, listeners=listeners, frame_server=services)


def diagnostics(port=8796, *, with_handles=True):
    from .camera import inventory, load_zed, windows_usb

    usb = windows_usb()
    link = hub_link(usb)
    processes = process_snapshot(port)
    sdk = inventory(load_zed())
    tokens = [p['pdo'] for p in usb['devices'] if '&PID_F780&MI_' in p['id'].upper() and p.get('pdo')]
    handle_rows = dict(status='NOT_REQUESTED', matches=[], inaccessible=[])
    if with_handles and tokens:
        payload = dict(pids=[p['pid'] for p in processes['processes']], tokens=tokens)
        try:
            output = subprocess.check_output([sys._base_executable, '-m', __name__, 'handles'],
                input=json.dumps(payload).encode(), timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
            handle_rows = json.loads(output)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            handle_rows['status'] = type(exc).__name__
    unavailable = any(d['path'] and d['state'].upper() == 'NOT AVAILABLE' for d in sdk['devices'])
    suspected = [p for p in processes['processes'] if p['pid'] in {h['pid'] for h in handle_rows['matches']}]
    return dict(utc=datetime.now(timezone.utc).isoformat(), usb=usb, link=link, sdk=sdk,
                handles=handle_rows, candidates_with_video_handle=suspected,
                finding=connection_state(usb['video_present'], usb['sensor_present'], link['speed'],
                                         bool(suspected) and unavailable, 'SDK_UNAVAILABLE' if unavailable else ''),
                **processes)


def query_file_handles(pids, tokens):
    """Duplicate selected processes' File handles read-only. A match is evidence, not exclusive ownership."""
    import msvcrt
    from ctypes import wintypes as w

    class Entry(c.Structure):
        _fields_ = [('object', c.c_void_p), ('pid', c.c_size_t), ('value', c.c_size_t),
                    ('access', w.ULONG), ('trace', w.USHORT), ('type', w.USHORT),
                    ('attrs', w.ULONG), ('reserved', w.ULONG)]

    class UnicodeString(c.Structure):
        _fields_ = [('length', w.USHORT), ('size', w.USHORT), ('address', c.c_void_p)]

    kernel = c.WinDLL('kernel32')
    nt = c.WinDLL('ntdll')
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.GetFileType.argtypes = [w.HANDLE]
    kernel.DuplicateHandle.argtypes = [w.HANDLE, w.HANDLE, w.HANDLE, c.POINTER(w.HANDLE), w.DWORD, w.BOOL, w.DWORD]
    nt.NtQueryObject.argtypes = [w.HANDLE, w.ULONG, c.c_void_p, w.ULONG, c.POINTER(w.ULONG)]
    needed = w.ULONG()
    size = 1 << 20
    for _ in range(9):
        raw = c.create_string_buffer(size)
        code = nt.NtQuerySystemInformation(64, raw, size, c.byref(needed))
        if code == 0:
            break
        size = max(size*2, needed.value+65536)
    else:
        return dict(status='SYSTEM_HANDLE_QUERY_FAILED', matches=[], inaccessible=pids)
    count = c.c_size_t.from_buffer(raw).value
    entries = (Entry * count).from_buffer(raw, 2*c.sizeof(c.c_size_t))
    # Identify the File object type using one ordinary handle, enumerated in the same snapshot.
    import os
    me = kernel.GetCurrentProcess()
    with open(__file__, 'rb') as known:
        file_handle = msvcrt.get_osfhandle(known.fileno())
        if nt.NtQuerySystemInformation(64, raw, size, c.byref(needed)) != 0:
            return dict(status='SYSTEM_HANDLE_SNAPSHOT_CHANGED', matches=[], inaccessible=pids)
        count = c.c_size_t.from_buffer(raw).value
        entries = (Entry * count).from_buffer(raw, 2*c.sizeof(c.c_size_t))
        file_type = next((e.type for e in entries if e.pid == os.getpid() and e.value == file_handle), None)
        if file_type is None:
            return dict(status='FILE_TYPE_UNKNOWN', matches=[], inaccessible=pids)
        selected = {pid: [] for pid in pids}
        for e in entries:
            if e.type == file_type and e.pid in selected:
                selected[e.pid].append(e.value)
    matches, inaccessible = [], []
    tokens = [token.casefold() for token in [*tokens, 'vid_2b03&pid_f780']]
    for pid, values in selected.items():
        owner = kernel.OpenProcess(0x0040, False, pid)
        if not owner:
            inaccessible.append(pid)
            continue
        try:
            for value in values:
                dup = w.HANDLE()
                if not kernel.DuplicateHandle(owner, value, me, c.byref(dup), 0, False, 2):
                    continue
                try:
                    if kernel.GetFileType(dup) == 3:  # Named pipes can block on name resolution.
                        continue
                    data = c.create_string_buffer(8192)
                    if nt.NtQueryObject(dup, 1, data, len(data), c.byref(needed)) == 0:
                        name = UnicodeString.from_buffer(data)
                        text = c.wstring_at(name.address, name.length//2) if name.address else ''
                        text_folded = text.casefold()
                        if any(text_folded == token or text_folded.startswith(token+'\\') or
                               token.startswith('vid_') and token in text_folded for token in tokens):
                            matches.append(dict(pid=pid, object=text))
                finally:
                    kernel.CloseHandle(dup)
        finally:
            kernel.CloseHandle(owner)
    return dict(status='PARTIAL' if inaccessible else 'SCANNED', matches=matches, inaccessible=inaccessible)


if __name__ == '__main__':
    if sys.argv[1:] == ['handles']:
        print(json.dumps(query_file_handles(**json.load(sys.stdin))))
