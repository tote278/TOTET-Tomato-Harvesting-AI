"""Local logging, device selection and metric serialization for independent CLIs."""
from __future__ import annotations

import logging
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from dataset import NAMES


class Tee:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile
        self.encoding = getattr(console, "encoding", None) or "utf-8"

    def write(self, text):
        self.logfile.write(text)
        self.logfile.flush()
        try:
            self.console.write(text)
        except UnicodeEncodeError:
            self.console.write(text.encode(self.encoding, errors="replace").decode(self.encoding))
        self.console.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.logfile.flush()

    def isatty(self):
        return False


@contextmanager
def logged(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    original_out, original_err = sys.stdout, sys.stderr
    restored = []
    with path.open("a", encoding="utf-8", buffering=1) as logfile:
        tee_out, tee_err = Tee(original_out, logfile), Tee(original_err, logfile)
        sys.stdout, sys.stderr = tee_out, tee_err
        # Ultralytics may already have a console handler created before this context.
        loggers = [logging.getLogger()] + [l for l in logging.root.manager.loggerDict.values() if isinstance(l, logging.Logger)]
        for logger in loggers:
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream in (original_out, original_err):
                    restored.append((handler, handler.stream))
                    handler.setStream(sys.stdout if handler.stream is original_out else sys.stderr)
        try:
            print(f"Started: {datetime.now().astimezone().isoformat()}; log: {path.resolve()}")
            yield
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            raise
        finally:
            for handler, stream in restored:
                handler.setStream(stream)
            # Imports during the context may register new handlers, including Ultralytics LOGGER.
            current_loggers = [logging.getLogger()] + [l for l in logging.root.manager.loggerDict.values() if isinstance(l, logging.Logger)]
            for logger in current_loggers:
                for handler in logger.handlers:
                    if isinstance(handler, logging.StreamHandler):
                        if handler.stream is tee_out:
                            handler.setStream(original_out)
                        elif handler.stream is tee_err:
                            handler.setStream(original_err)
            sys.stdout, sys.stderr = original_out, original_err


def resolve_device(value: str, torch_module=None) -> str:
    if torch_module is None:
        import torch as torch_module
    value = str(value).lower()
    if value == "auto":
        value = "0" if torch_module.cuda.is_available() else "cpu"
    if value == "cpu":
        print("WARNING: CPU selected; training can be slow. CUDA is optional.")
        return value
    if value.startswith("cuda:"):
        value = value.removeprefix("cuda:")
    if not torch_module.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in the installed PyTorch; use --device cpu or auto")
    if not value.isdigit() or int(value) >= torch_module.cuda.device_count():
        raise ValueError(f"Invalid CUDA device: {value}")
    return value


def verify_model_names(names) -> None:
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != dict(enumerate(NAMES)):
        raise ValueError(f"Model classes do not match this dataset: expected {NAMES}, got {names}")


def metrics_report(metrics, names) -> dict:
    result = dict(overall={str(k): float(v) for k, v in metrics.results_dict.items()},
                  per_class={}, speed_ms={str(k): float(v) for k, v in metrics.speed.items()})
    rows = {int(cid): i for i, cid in enumerate(metrics.box.ap_class_index)}
    for cid, name in names.items():
        values = metrics.box.class_result(rows[cid]) if cid in rows else (None,) * 4
        result["per_class"][name] = dict(zip(("precision", "recall", "mAP50", "mAP50-95"),
                                            (None if v is None else float(v) for v in values)))
        result["per_class"][name]["status"] = "PASS" if cid in rows else "UNKNOWN"
    return result
