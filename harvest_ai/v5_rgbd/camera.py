"""One ZED owner. Every published frame comes from a single successful grab."""

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import cv2

from .depth_settings import BASELINE_DEPTH, DepthSettings
from .geometry import FrameBindingError, Intrinsics, bind_frame


def load_zed():
    # Allow the existing CUDA venv to use only the system CPython's ZED package.
    # The venv's torch, NumPy and other libraries keep their normal import order.
    if importlib.util.find_spec('pyzed') is None and sys.prefix != sys.base_prefix:
        site = Path(sys.base_prefix) / 'Lib' / 'site-packages'
        package = site / 'pyzed' / '__init__.py'
        if package.is_file():
            spec = importlib.util.spec_from_file_location('pyzed', package)
            module = importlib.util.module_from_spec(spec)
            sys.modules['pyzed'] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop('pyzed', None)
                raise
    import pyzed.sl as sl
    return sl


def inventory(sl):
    site = Path(sl.__file__).parents[1]
    version = next((d.version for d in importlib.metadata.distributions(path=[str(site)])
                    if d.name.lower() == 'pyzed'), None)
    devices = [
        dict(model=str(d.camera_model), state=str(d.camera_state), input_type=str(d.input_type),
             serial_number=int(d.serial_number), path=d.path)
        for d in sl.Camera.get_device_list()
    ]
    return dict(python=sys.version.split()[0], python_path=sys.executable,
                pyzed=version, pyzed_path=sl.__file__, sdk=sl.Camera.get_sdk_version(), devices=devices)


def utc_from_ns(value):
    seconds, ns = divmod(value, 1_000_000_000)
    date = datetime.fromtimestamp(seconds, timezone.utc).replace(microsecond=ns // 1000)
    return date.isoformat().replace('+00:00', 'Z')


class GrabError(RuntimeError):
    pass


class CaptureFault(GrabError):
    def __init__(self, state, sdk_code, phase):
        self.state, self.sdk_code, self.phase = state, sdk_code, phase
        super().__init__(f'{phase}: {sdk_code}')


def classify_sdk_error(phase, code):
    code = code.upper().replace(' ', '_')
    if code in {'CAMERA_NOT_DETECTED', 'CAMERA_REBOOTING', 'CAMERA_NOT_INITIALIZED'}:
        return 'DISCONNECTED'
    if phase == 'open':
        return 'OPEN_ERROR'
    if phase in {'depth', 'xyz'} or code in {'CUDA_ERROR', 'NO_GPU_COMPATIBLE'}:
        return 'DEPTH_ERROR'
    return 'GRAB_ERROR'


def sdk_fault(phase, code):
    name = getattr(code, 'name', str(code)).upper().replace(' ', '_')
    return CaptureFault(classify_sdk_error(phase, name), name, phase)


def windows_usb():
    """Read the video and sensor interfaces separately. Port topology is not link speed."""
    command = r"""
$devices = @(Get-PnpDevice -PresentOnly -ErrorAction Stop | Where-Object { $_.InstanceId -like 'USB\VID_2B03&PID_F78*' } |
    ForEach-Object {
        $props = @{}
        Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_Parent,DEVPKEY_Device_Address,DEVPKEY_Device_PDOName,DEVPKEY_Device_LocationPaths -ErrorAction SilentlyContinue |
          ForEach-Object { $props[$_.KeyName] = $_.Data }
        [pscustomobject]@{ id=$_.InstanceId; class=$_.Class; status=$_.Status;
          locations=@($props.DEVPKEY_Device_LocationPaths | Where-Object { $_ });
          parent=$props.DEVPKEY_Device_Parent; port=$props.DEVPKEY_Device_Address; pdo=$props.DEVPKEY_Device_PDOName }
    })
$apps = @(Get-Process | Where-Object { $_.ProcessName -match '^ZED( |$)' } | Select-Object -ExpandProperty ProcessName)
ConvertTo-Json -InputObject @{devices=$devices; zed_apps=$apps} -Depth 5 -Compress
"""
    if sys.platform != 'win32':
        return dict(topology='UNKNOWN', video_present=None, sensor_present=None, devices=[], zed_apps=[])
    try:
        result = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', command],
                                check=True, capture_output=True, timeout=12,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        raw = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(topology='UNKNOWN', video_present=None, sensor_present=None, devices=[], zed_apps=[])
    video = [d for d in raw['devices'] if 'PID_F780' in d['id'].upper()]
    sensors = [d for d in raw['devices'] if 'PID_F781' in d['id'].upper()]
    locations = [location for d in video for location in d['locations']]
    topology = 'VIDEO_NOT_ENUMERATED' if not video else 'UNKNOWN'
    if any(re.search(r'ACPI\(SS\d+\)', loc, re.I) for loc in locations):
        topology = 'SUPERSPEED_PORT'
    elif any(re.search(r'ACPI\(HS\d+\)', loc, re.I) for loc in locations):
        topology = 'HIGH_SPEED_PORT'
    return dict(topology=topology, video_present=bool(video), sensor_present=bool(sensors), **raw)


class Zed:
    def __init__(self, *, depth_mode=BASELINE_DEPTH.mode, resolution='HD720', fps=30, serial=None,
                 minimum_m=BASELINE_DEPTH.minimum_m, maximum_m=BASELINE_DEPTH.maximum_m, depth_settings=None):
        self.sl = sl = load_zed()
        self.camera = None
        self.sdk_object_created = False
        self.owner = None
        self.cleanup_ok = None
        self.options = dict(resolution=resolution, fps=fps, serial=serial)
        self.depth_settings = DepthSettings.parse(depth_settings) if depth_settings is not None else DepthSettings(
            mode=depth_mode, minimum_m=minimum_m, maximum_m=maximum_m)
        self.runtime_token = None
        self.runtime_read_pending = False
        self.inventory = inventory(sl)
        self.session_id = 'zed-' + uuid4().hex
        self.index, self.previous_ns = 0, 0
        self.image = self.depth = self.xyz = self.right = None
        self.capture_stereo = False
        self.stereo_calibration = None
        self.metadata = None

    def __enter__(self):
        from .ownership import InstanceLock

        owner = InstanceLock('capture')
        if not owner.acquire():
            raise CaptureFault('CAMERA_BUSY', 'PROJECT_CAPTURE_LOCK_HELD', 'ownership')
        self.owner = owner
        try:
            return self._open()
        except BaseException:
            self.close()
            raise

    def _open(self):
        opt, sl, depth = self.options, self.sl, self.depth_settings
        devices = [d for d in self.inventory['devices'] if d['model'] == 'ZED 2'
                   and (opt['serial'] is None or opt['serial'] == d['serial_number'])]
        devices = [d for d in devices if d['path']]
        if not devices:
            raise CaptureFault('DISCONNECTED', 'VIDEO_DEVICE_NOT_ENUMERATED', 'enumerate')
        if len(devices) != 1:
            raise CaptureFault('OPEN_ERROR', 'SELECT_ONE_CAMERA_BY_SERIAL', 'enumerate')
        device = devices[0]
        if device['state'].upper() != 'AVAILABLE':
            raise CaptureFault('OPEN_ERROR', f"DEVICE_PRESENT_{device['state'].replace(' ', '_')}", 'enumerate')
        params = sl.InitParameters()
        params.set_from_serial_number(device['serial_number'])
        params.camera_resolution = getattr(sl.RESOLUTION, opt['resolution'])
        params.camera_fps = opt['fps']
        params.depth_mode = getattr(sl.DEPTH_MODE, depth.mode)
        params.depth_precision = getattr(sl.DEPTH_PRECISION, depth.precision)
        params.depth_stabilization = depth.stabilization
        params.coordinate_units = sl.UNIT.METER
        params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        params.depth_minimum_distance = depth.minimum_m
        params.depth_maximum_distance = depth.maximum_m
        params.open_timeout_sec = 0
        params.async_grab_camera_recovery = True
        self.camera = sl.Camera()
        self.sdk_object_created = True
        status = self.camera.open(params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise sdk_fault('open', status)
        self.image, self.depth, self.xyz = sl.Mat(), sl.Mat(), sl.Mat()
        info = self.camera.get_camera_information()
        cfg = info.camera_configuration
        calibration = cfg.calibration_parameters
        lens = calibration.left_cam
        actual = self.camera.get_init_parameters()
        effective = dict(mode=actual.depth_mode.name, precision=actual.depth_precision.name,
                         minimum_m=float(actual.depth_minimum_distance), maximum_m=float(actual.depth_maximum_distance),
                         stabilization=int(actual.depth_stabilization))
        self.k = Intrinsics(cfg.resolution.width, cfg.resolution.height, lens.fx, lens.fy,
                            lens.cx, lens.cy, effective['minimum_m'], effective['maximum_m'])
        self.metadata = dict(session_id=self.session_id, camera_model=str(info.camera_model),
                             serial_number=int(info.serial_number), input_type=str(info.input_type),
                             device_path=device['path'], sdk=self.inventory['sdk'],
                             firmware_version=int(cfg.firmware_version), configured_fps=int(cfg.fps),
                             depth_mode=effective['mode'], coordinate_system='IMAGE',
                             reference_frame='LEFT_RECTIFIED_CAMERA', axes=['right', 'down', 'forward'],
                             unit='m', rgb_view='LEFT_RECTIFIED', intrinsics=asdict(self.k),
                             rectified_distortion=list(map(float, lens.disto)),
                             timestamp_clock='SDK_DEFAULT_SYSTEM_CLOCK', depth=dict(sdk_init=effective))
        self.apply_depth_runtime(depth.runtime_token(0))
        return self

    def enable_stereo(self):
        if self.right is not None:
            return
        cfg = self.camera.get_camera_information().camera_configuration
        calibration = cfg.calibration_parameters
        right = calibration.right_cam
        transform = calibration.stereo_transform
        self.stereo_calibration = dict(
            rgb_view='RIGHT_RECTIFIED', calibration_space='SDK_RECTIFIED_IMAGE',
            right_intrinsics={key: float(getattr(right, key)) for key in ('fx', 'fy', 'cx', 'cy')},
            right_distortion=list(map(float, right.disto)),
            sdk_stereo_translation_m=transform.get_translation().get().tolist(),
            sdk_stereo_rotation=transform.get_rotation_matrix().r.tolist())
        self.right = self.sl.Mat()

    def apply_depth_runtime(self, token):
        if self.runtime_token == token:
            return
        self.depth_settings = self.depth_settings.with_runtime_token(token)
        self.runtime = self.sl.RuntimeParameters()
        self.runtime.measure3D_reference_frame = self.sl.REFERENCE_FRAME.CAMERA
        for key, value in self.depth_settings.runtime_fields().items():
            setattr(self.runtime, key, value)
        self.runtime_token = token
        self.runtime_read_pending = True
        state = dict(self.metadata['depth'], requested=self.depth_settings.payload(), sdk_runtime=None, runtime_token=token)
        self.metadata = dict(self.metadata, depth=state)

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.owner is None:
            return
        camera, self.camera = self.camera, None
        mats = self.image, self.depth, self.xyz, getattr(self, 'right', None)
        self.image = self.depth = self.xyz = self.right = None
        self.cleanup_ok = True
        try:
            if camera is not None:
                camera.close()
        except Exception:
            self.cleanup_ok = False
            logging.exception('ZED SDK close failed')
        finally:
            try:
                for mat in mats:
                    if mat is not None:
                        try:
                            mat.free()
                        except Exception:
                            self.cleanup_ok = False
                            logging.exception('ZED SDK buffer cleanup failed')
            finally:
                self.owner.release()
                self.owner = None

    def capture(self):
        sl, camera = self.sl, self.camera
        start = perf_counter()
        code = camera.grab(self.runtime)
        if code != sl.ERROR_CODE.SUCCESS:
            raise sdk_fault('grab', code)
        if self.runtime_read_pending:
            actual = camera.get_runtime_parameters()
            sdk_runtime = {key: getattr(actual, key) for key in BASELINE_DEPTH.runtime_fields()}
            self.metadata = dict(self.metadata, depth=dict(self.metadata['depth'], sdk_runtime=sdk_runtime))
            self.runtime_read_pending = False
        after_grab = perf_counter()
        timestamp = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        streams = (
            ('LEFT', self.image, camera.retrieve_image, sl.VIEW.LEFT),
            ('DEPTH', self.depth, camera.retrieve_measure, sl.MEASURE.DEPTH),
            ('XYZ', self.xyz, camera.retrieve_measure, sl.MEASURE.XYZ),
        )
        if self.capture_stereo:
            self.enable_stereo()
            streams += (('RIGHT', self.right, camera.retrieve_image, sl.VIEW.RIGHT),)
        stamps = []
        retrieval_ms = {}
        for name, mat, retrieve, view in streams:
            retrieve_start = perf_counter()
            code = retrieve(mat, view, sl.MEM.CPU)
            if code != sl.ERROR_CODE.SUCCESS:
                raise sdk_fault(name.lower(), code)
            stamps.append(mat.timestamp.get_nanoseconds())
            retrieval_ms[f'{name.lower()}_retrieve_ms'] = (perf_counter()-retrieve_start)*1000
        if timestamp != camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds():
            raise CaptureFault('GRAB_ERROR', 'TIMESTAMP_CHANGED_DURING_RETRIEVAL', 'bind')
        binding_start = perf_counter()
        try:
            right = cv2.cvtColor(self.right.get_data(), cv2.COLOR_BGRA2RGB) if self.capture_stereo else None
            frame = bind_frame(f'{self.session_id}-{self.index:06}', timestamp, self.previous_ns, stamps[:3], self.k,
                               cv2.cvtColor(self.image.get_data(), cv2.COLOR_BGRA2RGB), self.depth.get_data(),
                               self.xyz.get_data()[..., :3], unit='m',
                               right_rgb=right, right_timestamp_ns=stamps[3] if self.capture_stereo else None)
        except FrameBindingError as exc:
            raise CaptureFault('GRAB_ERROR',
                               f'TIMESTAMP_MISMATCH image={timestamp} previous={self.previous_ns} mats={stamps}',
                               'bind') from exc
        self.previous_ns = timestamp
        self.index += 1
        end = perf_counter()
        return frame, dict(grab_ms=(after_grab-start)*1000, transfer_ms=(end-after_grab)*1000,
                           binding_ms=(end-binding_start)*1000, **retrieval_ms,
                           sdk_fps=float(camera.get_current_fps()))
