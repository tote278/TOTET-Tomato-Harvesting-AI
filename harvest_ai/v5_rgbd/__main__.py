"""ZED 2 RGB-D research tools for the Windows laptop."""

import argparse
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from .camera import inventory, load_zed, windows_usb
from .depth_settings import BASELINE_DEPTH, DEPTH_MODES, NEAR_DEPTH, PRECISIONS, DepthSettings
from .engine import telemetry


def spot_arg(value):
    try:
        parts = value.split(',')
        label, u, v = parts[:3]
        reference = float(parts[3]) if len(parts) == 4 else None
        if (len(parts) not in (3, 4) or not label or int(u) < 0 or int(v) < 0
                or (reference is not None and (not math.isfinite(reference) or reference <= 0))):
            raise ValueError
        return dict(label=label, u=int(u), v=int(v), reference_z_m=reference)
    except ValueError:
        raise argparse.ArgumentTypeError('Expected label,u,v[,reference_z_m]')


def options(parser):
    parser.add_argument('--serial', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', '0'], default='auto')
    parser.add_argument('--depth-profile', choices=['baseline', 'near'])
    parser.add_argument('--depth-mode', choices=DEPTH_MODES)
    parser.add_argument('--depth-precision', choices=PRECISIONS)
    parser.add_argument('--resolution', choices=['HD720', 'HD1080', 'HD2K', 'VGA'], default='HD720')
    parser.add_argument('--fps', type=int, choices=[15, 30, 60, 100], default=30)
    parser.add_argument('--min-depth', type=float, metavar='METERS')
    parser.add_argument('--max-depth', type=float, metavar='METERS')
    parser.add_argument('--depth-stabilization', type=int)
    parser.add_argument('--depth-confidence', type=int)
    parser.add_argument('--texture-confidence', type=int)
    parser.add_argument('--remove-saturated-areas', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--harvest', action='store_true', help='Enable V5.2 fruit-first research overlays')
    parser.add_argument('--cnn-compare', action='store_true', help='Optional CNN comparison with --harvest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('probe', help='Enumerate camera and software without opening it')
    smoke = sub.add_parser('smoke', help='Bounded live capture and optional YOLO inference')
    options(smoke)
    smoke.add_argument('--rgbd-only', action='store_true')
    smoke.add_argument('--seconds', type=float, default=10)
    smoke.add_argument('--frames', type=int, default=60)
    smoke.add_argument('--timeout', type=float, default=150)
    smoke.add_argument('--name', default='smoke-'+uuid4().hex[:12])
    smoke.add_argument('--spot', action='append', type=spot_arg, default=[])
    serve = sub.add_parser('serve', help='Browser dashboard on localhost')
    options(serve)
    serve.add_argument('--port', type=int, help='Defaults to 8796 for ZED and 8797 for image_dir')
    serve.add_argument('--source', choices=['zed', 'image_dir'], default='zed')
    serve.add_argument('--image-dir', type=Path)
    serve.add_argument('--pipeline', choices=['serial', 'latest'], default='serial', help='Live RGB-D scheduling')
    serve.add_argument('--v62-live', action='store_true', help='Enable the V6.2 research tab in the ZED dashboard')
    images = sub.add_parser('image-export', help='Batch export research results for a folder of images')
    images.add_argument('--source', choices=['image_dir'], default='image_dir')
    images.add_argument('--image-dir', type=Path, required=True)
    images.add_argument('--output', type=Path, required=True)
    images.add_argument('--harvest', action='store_true')
    images.add_argument('--device', choices=['auto', 'cpu', '0'], default='auto')
    images.add_argument('--select', action='append', default=[], metavar='IMAGE_ID=PREDICTION_ID')
    export = sub.add_parser('prepare-v4', help='Create a new V4 catalog of native RGB and cached proposals')
    export.add_argument('--name', required=True)
    export.add_argument('samples', nargs='+', type=Path)
    audit = sub.add_parser('audit-v5', help='Diagnose an existing V5 smoke run without opening the camera')
    audit.add_argument('run', type=Path)
    audit.add_argument('--name', required=True)
    audit.add_argument('--device', choices=['auto', 'cpu', '0'], default='auto')
    sub.add_parser('harvest-inventory', help='Verify hashes for the five pinned checkpoints')
    replay = sub.add_parser('harvest-replay', help='Run V5.2 on one already saved native ZED2 RGB-D sample')
    replay.add_argument('sample', type=Path)
    replay.add_argument('--name', required=True)
    replay.add_argument('--device', choices=['auto', 'cpu', '0'], default='auto')
    replay.add_argument('--cnn-compare', action='store_true')
    args = parser.parse_args()
    if args.command == 'probe':
        import torch
        print(json.dumps(dict(inventory=inventory(load_zed()), usb=windows_usb(), resources=telemetry(),
                              torch=torch.__version__, torch_cuda=torch.version.cuda,
                              cuda_available=torch.cuda.is_available()), indent=2))
        return 0
    if args.command == 'prepare-v4':
        from .samples import prepare_v4
        print(prepare_v4(args.samples, args.name))
        return 0
    if args.command == 'audit-v5':
        from .audit import audit_run
        print(audit_run(args.run, args.name, args.device))
        return 0
    if args.command == 'harvest-inventory':
        from .harvest_models import inventory_models
        print(json.dumps(inventory_models(), indent=2))
        return 0
    if args.command == 'harvest-replay':
        from .harvest_models import replay_saved
        print(replay_saved(args.sample, args.name, args.device, args.cnn_compare))
        return 0
    if getattr(args, 'source', None) == 'image_dir':
        from .image_dir import export_results, open_source

        if not args.image_dir:
            parser.error('--source image_dir requires --image-dir')
        if getattr(args, 'cnn_compare', False):
            parser.error('--cnn-compare is only available for the ZED or RGB-D replay source')
        if getattr(args, 'v62_live', False):
            parser.error('--v62-live requires --source zed')
        try:
            if args.command == 'serve':
                from .image_dashboard import serve as serve_images

                port = 8797 if args.port is None else args.port
                if not 1024 <= port <= 65535:
                    parser.error('Expected port 1024..65535')
                return serve_images(port, open_source(args.image_dir, args.device, args.harvest))
            selected = {}
            for assignment in args.select:
                key, sep, prediction = assignment.partition('=')
                if not args.harvest or not sep or not key or not prediction or key in selected:
                    parser.error('--select requires --harvest and a unique IMAGE_ID=PREDICTION_ID')
                selected[key] = prediction
            source = open_source(args.image_dir, args.device, args.harvest)
            print(export_results(source, args.output, selected=selected))
            return 0
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.cnn_compare and not args.harvest:
        parser.error('--cnn-compare requires --harvest')
    profile = ({'baseline':BASELINE_DEPTH, 'near':NEAR_DEPTH}[args.depth_profile].payload()
               if args.depth_profile else {})
    depth_values = dict(mode=args.depth_mode, precision=args.depth_precision, minimum_m=args.min_depth,
                        maximum_m=args.max_depth, stabilization=args.depth_stabilization,
                        confidence=args.depth_confidence, texture_confidence=args.texture_confidence,
                        remove_saturated=args.remove_saturated_areas)
    overrides = profile | {key: value for key, value in depth_values.items() if value is not None}
    camera = dict(resolution=args.resolution, fps=args.fps, serial=args.serial, depth_settings=overrides)
    if args.command == 'serve':
        if args.image_dir:
            parser.error('--image-dir requires --source image_dir')
        port = 8796 if args.port is None else args.port
        if not 1024 <= port <= 65535:
            parser.error('Expected port 1024..65535')
        from .server import run_server
        try:
            return run_server(camera, args.device, port, enable_harvest=args.harvest, cnn_compare=args.cnn_compare,
                              pipeline_mode=args.pipeline, enable_v62=args.v62_live)
        except ValueError as exc:
            parser.error(str(exc))
    if args.rgbd_only and args.harvest:
        parser.error('--harvest requires Laboro YOLO')
    if (not 0 < args.seconds <= 60 or not 1 <= args.frames <= 600 or not 1 <= args.timeout <= 300
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', args.name)
            or len({row['label'] for row in args.spot}) != len(args.spot)):
        parser.error('Invalid smoke limits, name or duplicate reference labels')
    from .smoke import run_smoke
    try:
        camera['depth_settings'] = DepthSettings.parse(BASELINE_DEPTH.payload() | overrides).payload()
    except ValueError as exc:
        parser.error(str(exc))
    return run_smoke(dict(camera=camera, rgbd_only=args.rgbd_only, device=args.device, seconds=args.seconds,
                          frames=args.frames, spots=args.spot, harvest=args.harvest,
                          cnn_compare=args.cnn_compare), args.name, args.timeout)


if __name__ == '__main__':
    raise SystemExit(main())
