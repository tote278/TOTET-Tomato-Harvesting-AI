"""Extract native-size PNG frames from a local MP4 for RGB-only research."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .engine import sha256
from .samples import RUNTIME, publish, write_json

EXTRACTED = RUNTIME/'image_dir_inputs'/'extracted'


def extract_frames(video, output, *, every_n_frames=None, every_seconds=None):
    video = Path(video).resolve(strict=True)
    target = Path(output).absolute()
    if video.suffix.lower() != '.mp4' or not video.is_file():
        raise ValueError('Expected a local MP4 file')
    if (every_n_frames is None) == (every_seconds is None):
        raise ValueError('Specify exactly one frame interval')
    if every_n_frames is not None and (type(every_n_frames) is not int or every_n_frames < 1):
        raise ValueError('Frame interval must be a positive integer')
    if every_seconds is not None and (not math.isfinite(every_seconds) or every_seconds <= 0):
        raise ValueError('Seconds interval must be finite and positive')
    if target.exists():
        raise FileExistsError(f'Frame output already exists: {target}')
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot decode {video.name}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        has_fps = math.isfinite(fps) and fps > 0
        if every_seconds is not None and not has_fps:
            raise ValueError('The MP4 has no usable FPS. Choose --every-n-frames instead.')
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.extracted-', dir=target.parent) as directory:
            stage = Path(directory)/'frames'
            stage.mkdir()
            records = []
            index = 0
            next_time = 0.
            while True:
                ok, pixels = capture.read()
                if not ok:
                    break
                time_s = index/fps if has_fps else None
                take = index % every_n_frames == 0 if every_n_frames is not None else time_s+1e-9 >= next_time
                if take:
                    name = f'frame-{index:08}.png'
                    encoded, png = cv2.imencode('.png', pixels)
                    if not encoded:
                        raise ValueError(f'Cannot encode frame {index}')
                    (stage/name).write_bytes(png.tobytes())
                    records.append(dict(file=name, source_frame_index=index, nominal_time_s=time_s))
                    if every_seconds is not None:
                        # If the interval is shorter than a frame period, every frame is selected.
                        interval = max(every_seconds, 1/fps)
                        next_time = (math.floor((time_s+1e-9)/interval)+1)*interval
                index += 1
            if not records:
                raise ValueError('No video frame could be decoded')
            write_json(stage/'frames.json', dict(source=video.name, source_sha256=sha256(video),
                                                 timing='NOMINAL_FPS', fps=fps if has_fps else None,
                                                 every_n_frames=every_n_frames, every_seconds=every_seconds,
                                                 decoded_frames=index, frames=records))
            return publish(stage, target)
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path)
    interval = parser.add_mutually_exclusive_group(required=True)
    interval.add_argument('--every-n-frames', type=int)
    interval.add_argument('--every-seconds', type=float)
    args = parser.parse_args()
    try:
        print(extract_frames(args.video, args.output or EXTRACTED/args.video.stem,
                             every_n_frames=args.every_n_frames, every_seconds=args.every_seconds))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
