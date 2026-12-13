"""Windows entry points for V6 segmentation research."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
from functools import partial
import math
import msvcrt
import os
from pathlib import Path
import shutil
import sys
import traceback
import uuid

from data_v6 import ROOT, load_dataset, publish, read_json, sha, write_json


sys.path.append(str(ROOT / "extras"))
WEIGHTS = ROOT / "weights" / "yolo11n-seg.pt"
WEIGHTS_SHA = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
AMP_WEIGHTS_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
RUNS = ROOT / "runs"
FULL = RUNS / "v6"
OPTIONS = read_json(ROOT / "training_config.json")
IMGSZ = OPTIONS["imgsz"]
INFERENCE = dict(imgsz=IMGSZ, conf=0.25, iou=0.70, retina_masks=True, verbose=False)
LOCAL_SETTINGS = dict(sync=False, clearml=False, comet=False, dvc=False, hub=False,
                      mlflow=False, neptune=False, raytune=False, wandb=False, tensorboard=True,
                      weights_dir=str(ROOT / "weights"), datasets_dir=str(ROOT / "runtime" / "datasets"),
                      runs_dir=str(RUNS))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


@contextmanager
def run_lock():
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".v6.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError("A V6 training or finalization command is already running") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def runtime():
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "runtime" / "settings")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["MPLCONFIGDIR"] = str(ROOT / "runtime" / "matplotlib")
    import torch
    from ultralytics import YOLO, settings
    from ultralytics import utils
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf"
    if font.is_file() and not (utils.USER_CONFIG_DIR / "Arial.ttf").exists():
        shutil.copyfile(font, utils.USER_CONFIG_DIR / "Arial.ttf")
    settings.update({k: v for k, v in LOCAL_SETTINGS.items() if k in settings})
    utils.WEIGHTS_DIR = ROOT / "weights"
    if not torch.cuda.is_available():
        raise ValueError("CUDA runtime unavailable. Use the project .venv and inspect nvidia-smi")
    return torch, YOLO


def pretrained():
    if sha(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("Official V6 pretrained checkpoint SHA256 mismatch")
    return str(WEIGHTS)


def profile(destination):
    torch, YOLO = runtime()
    model = YOLO(pretrained()).model.fuse(verbose=False).eval().cuda().half()
    samples = []
    with torch.inference_mode():
        for batch in (1, 4, 8):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline_free, total = torch.cuda.mem_get_info()
            try:
                inputs = torch.full((batch, 3, IMGSZ, IMGSZ), 0.5, device="cuda", dtype=torch.float16)
                heads = model(inputs)
                torch.cuda.synchronize()
                if not all(torch.isfinite(head).all() for head in heads[0]):
                    raise ValueError("Nonfinite segmentation output during CUDA probe")
                del inputs, heads
                samples.append(dict(batch=batch, status="PASS", free_before=baseline_free,
                                    peak_allocated=torch.cuda.max_memory_allocated(),
                                    peak_reserved=torch.cuda.max_memory_reserved()))
            except torch.cuda.OutOfMemoryError:
                samples.append(dict(batch=batch, status="OOM", free_before=baseline_free))
                break
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  total_bytes=total, probe="pretrained FP16 inference, synthetic tensor, size 640",
                  results=samples, proposed_training_batch=4, training_fit="UNKNOWN")
    write_json(destination, report)
    print(destination)


def atomic_trainer():
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class V6SegmentationTrainer(SegmentationTrainer):
        def save_model(self):
            # Preserve the most recent complete checkpoint if interrupted while writing.
            original = self.last, self.best
            temporary = [path.with_name(f".{path.name}.writing") for path in original]
            for path in temporary:
                path.unlink(missing_ok=True)
            self.last, self.best = temporary
            try:
                saved = super().save_model()
                if saved:
                    for source, target in zip(temporary, original):
                        if source.exists():
                            source.replace(target)
                return saved
            finally:
                self.last, self.best = original

    return V6SegmentationTrainer


def check_metrics(trainer):
    values = trainer.label_loss_items(trainer.tloss, prefix="train")
    if not values or not all(math.isfinite(float(value)) for value in values.values()):
        raise ValueError("Nonfinite or missing training loss")


def check_receipt(run, dataset):
    receipt = read_json(run / "v6_inputs.json")
    if receipt["manifest_sha256"] != sha(dataset / "manifest.json") or Path(receipt["dataset"]) != dataset:
        raise ValueError("Run was started with another V6 dataset revision")
    return receipt


def checkpoint_hashes(run):
    return {name: sha(run / "weights" / name) for name in ("best.pt", "last.pt")}


def smoke_receipt_path(dataset):
    return RUNS / "smoke-receipts" / f"{sha(dataset / 'manifest.json')}.json"


def require_smoke(dataset):
    path = smoke_receipt_path(dataset)
    if not path.is_file():
        raise ValueError("Run a successful V6 smoke test on this dataset before starting full training")
    smoke = read_json(path)
    if (smoke.get("manifest_sha256") != sha(dataset / "manifest.json")
            or smoke.get("pretrained_sha256") != WEIGHTS_SHA or smoke.get("status") != "PASS"
            or smoke.get("training_config_sha256") != sha(ROOT / "training_config.json")):
        raise ValueError("A successful V6 smoke run is required for this dataset and configuration")


def train(args, dataset):
    with run_lock():
        smoke_receipt = smoke_receipt_path(dataset)
        run = FULL if args.command != "smoke" else RUNS / f"smoke-{stamp()}"
        if sha(ROOT / "weights" / "yolo26n.pt") != AMP_WEIGHTS_SHA:
            raise ValueError("Local weights for Ultralytics AMP check are missing or changed")
        torch, YOLO = runtime()
        if args.command == "resume":
            receipt = check_receipt(run, dataset)
            if receipt.get("training_config_sha256") not in (None, sha(ROOT / "training_config.json")):
                raise ValueError("Training configuration changed since this run began")
            if (run / "completed.json").exists() or (run / "locked").exists():
                raise ValueError("The run has already completed or is locked")
            path = run / "weights" / "last.pt"
            if not path.is_file():
                raise ValueError(f"No last.pt to resume: {path}")
            model = YOLO(str(path))
            ckpt = model.ckpt
            if not ckpt or ckpt.get("epoch", -1) < 0 or ckpt.get("optimizer") is None:
                raise ValueError("last.pt has no optimizer/epoch state for a true resume")
            if ckpt["epoch"] + 1 >= receipt["options"]["epochs"]:
                raise ValueError("Checkpoint already reached the configured epoch limit")
            options = dict(data=str(dataset / "data.yaml"), resume=True, device=0, save_dir=str(run), workers=0)
        else:
            if args.command == "train":
                require_smoke(dataset)
            model = YOLO(pretrained())
            run.mkdir(parents=True, exist_ok=False)
            options = dict(OPTIONS, epochs=args.epochs if args.command == "smoke" else OPTIONS["epochs"],
                           data=str(dataset / "data.yaml"), project=str(RUNS), name=run.name, exist_ok=True)
            write_json(run / "v6_inputs.json", dict(dataset=str(dataset), manifest_sha256=sha(dataset / "manifest.json"),
                       pretrained_sha256=WEIGHTS_SHA, options=options,
                       annotation_mode=args.annotation_mode, variant=args.variant,
                       training_config_sha256=sha(ROOT / "training_config.json")))
        model.add_callback("on_train_epoch_end", check_metrics)
        torch.cuda.reset_peak_memory_stats()
        model.train(trainer=atomic_trainer(), **options)
        metrics_path = run / "results.csv"
        with metrics_path.open(encoding="utf-8", newline="") as stream:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(stream)]
        columns = ("train/seg_loss", "val/seg_loss", "metrics/mAP50(M)", "metrics/mAP50-95(M)")
        if not rows or any(not math.isfinite(float(row[key])) for row in rows for key in columns):
            raise ValueError("Segmentation loss or validation mask metrics missing/nonfinite")
        result = dict(status="PASS", weights=checkpoint_hashes(run), annotation_mode=args.annotation_mode,
                      variant=args.variant, training_config_sha256=sha(ROOT / "training_config.json"),
                      peak_vram_allocated=torch.cuda.max_memory_allocated(),
                      peak_vram_reserved=torch.cuda.max_memory_reserved(),
                      amp=bool(model.trainer.amp), metrics_sha256=sha(metrics_path), epochs_logged=len(rows))
        write_json(run / "completed.json", result)
        if args.command == "smoke":
            receipt = check_receipt(run, dataset)
            smoke_receipt.parent.mkdir(exist_ok=True)
            temporary = smoke_receipt.with_name(f".smoke-{uuid.uuid4().hex}.json")
            write_json(temporary, dict(result, run=str(run), manifest_sha256=receipt["manifest_sha256"],
                                        pretrained_sha256=WEIGHTS_SHA, batch=options["batch"]))
            temporary.replace(smoke_receipt)


def lock_checkpoint(dataset):
    check_receipt(FULL, dataset)
    result = read_json(FULL / "completed.json")
    if result["status"] != "PASS" or result["weights"] != checkpoint_hashes(FULL):
        raise ValueError("Completed training checkpoint verification failed")
    val = read_json(FULL / "validation" / "metrics.json")
    if (val["split"] != "val" or val["checkpoint_sha256"] != result["weights"]["best.pt"]
            or val["manifest_sha256"] != sha(dataset / "manifest.json") or val["inference"] != INFERENCE):
        raise ValueError("Validate this exact best.pt and evaluation configuration before test lock")

    def build(stage):
        shutil.copyfile(FULL / "weights" / "best.pt", stage / "best.pt")
        write_json(stage / "lock.json", dict(checkpoint_sha256=sha(stage / "best.pt"),
                   manifest_sha256=sha(dataset / "manifest.json"), inference=INFERENCE, created_utc=stamp(),
                   validation_sha256=sha(FULL / "validation" / "metrics.json")))

    publish(FULL / "locked", build)


def final_checkpoint(dataset):
    folder = FULL / "locked"
    receipt = read_json(folder / "lock.json")
    model = folder / "best.pt"
    if (receipt["checkpoint_sha256"] != sha(model)
            or receipt["manifest_sha256"] != sha(dataset / "manifest.json") or receipt["inference"] != INFERENCE):
        raise ValueError("Locked checkpoint, dataset or evaluation settings changed")
    return model


def tensorboard(log_root):
    from tensorboard import program
    if not any(log_root.rglob("events.out.tfevents.*")):
        raise ValueError(f"No local TensorBoard event files at {log_root}")
    board = program.TensorBoard()
    board.configure(argv=[None, "--logdir", str(log_root), "--host", "127.0.0.1", "--port", "6006"])
    print(board.launch(), flush=True)
    import threading
    threading.Event().wait()


def full_run(args, dataset, manifest):
    args.annotation_mode = manifest.get("annotation_mode", "HUMAN_REVIEWED")
    args.variant = manifest.get("variant", "full_frame")
    experiments = {"SOURCE_ANNOTATED / EXPERIMENTAL_UNREVIEWED": args.experimental_source,
                   "SOURCE_ANNOTATED": args.experimental_source,
                   "AUTO_ASSISTED": args.experimental_auto_assisted}
    if args.annotation_mode in experiments and not experiments[args.annotation_mode]:
        raise ValueError("Use --experimental-source for SOURCE_ANNOTATED or --experimental-auto-assisted for AUTO_ASSISTED")
    if args.annotation_mode == "SOURCE_ANNOTATED / EXPERIMENTAL_UNREVIEWED":
        if args.variant not in ("full_frame", "roi") or dataset != ROOT / f"dataset_v61_source_{args.variant}":
            raise ValueError("Expected the staged v7 dataset built by source_v61.py")
        return RUNS / f"v61-source-{args.variant}"
    if args.annotation_mode in ("SOURCE_ANNOTATED", "AUTO_ASSISTED"):
        from data_v611 import dataset_location
        tier = "source" if args.annotation_mode == "SOURCE_ANNOTATED" else "auto"
        revision = manifest.get("v611_revision", "")
        expected = dataset_location(tier, args.variant, revision)
        if manifest.get("v611_gate") != "PASS" or dataset != expected:
            raise ValueError("Expected an approved V6.1.1 experiment published by data_v611.py")
        suffix = "" if revision == "r1" else f"-{revision}"
        return RUNS / f"v611-{tier}-{args.variant}{suffix}"
    if args.annotation_mode != "HUMAN_REVIEWED" or args.experimental_source or args.experimental_auto_assisted:
        raise ValueError("Dataset annotation mode and experiment switch do not agree")
    return RUNS / "v6"


def execute(args, log_dir):
    global FULL
    if args.command == "profile":
        profile(log_dir / "cuda_profile.json")
        return
    if args.command == "tensorboard" and args.dataset is None:
        tensorboard(RUNS)
        return
    dataset = (args.dataset or (ROOT / "dataset")).resolve()
    if not (dataset / "manifest.json").is_file():
        raise ValueError(f"No approved V6 dataset at {dataset}. See README.md and evidence/annotation_audit.json.")
    manifest = load_dataset(dataset)
    FULL = full_run(args, dataset, manifest)
    if args.command == "tensorboard":
        tensorboard(FULL)
        return
    if args.dry_run:
        if args.command == "train":
            require_smoke(dataset)
        print(f"PASS data/manifest verification. Command {args.command}. Classes {manifest['names']}. "
              f"Batch {OPTIONS['batch']}. Full run {FULL}.")
        return
    if args.command in ("train", "smoke", "resume"):
        train(args, dataset)
        return
    from metrics_v6 import evaluate, export_onnx
    with run_lock():
        if args.command == "lock":
            lock_checkpoint(dataset)
            return
        if args.command == "validate":
            check_receipt(FULL, dataset)
            receipt = read_json(FULL / "completed.json")
            if receipt["weights"] != checkpoint_hashes(FULL):
                raise ValueError("Checkpoint changed after training")
            path, split = FULL / "weights" / "best.pt", "val"
        else:
            path, split = final_checkpoint(dataset), "test"
        _, YOLO = runtime()
        if args.command == "export":
            output = FULL / "onnx"
            publish(output, partial(export_onnx, YOLO, path, dataset, manifest, INFERENCE))
            if read_json(output / "parity.json")["status"] != "PASS":
                raise ValueError(f"ONNX parity failed. See {output / 'parity.json'}")
        else:
            output = FULL / ("validation" if split == "val" else "test")
            publish(output, partial(evaluate, YOLO, path, dataset, manifest, split, INFERENCE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "smoke", "train", "resume", "validate",
                                           "lock", "evaluate", "export", "tensorboard"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=1, choices=(1, 2, 3), help="smoke epochs")
    parser.add_argument("--dry-run", action="store_true")
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--experimental-source", action="store_true",
                        help="Run explicitly on the isolated v7 source-annotated experiment")
    experiments.add_argument("--experimental-auto-assisted", action="store_true",
                             help="Run explicitly on the isolated V6.1.1 auto-assisted experiment")
    parser.add_argument("--phase", choices=("validate", "lock", "test"), default="test",
                        help="evaluation only: validate, freeze checkpoint, or evaluate the held-out test")
    args = parser.parse_args()
    if args.command == "evaluate" and args.phase != "test":
        args.command = args.phase
    elif args.phase != "test":
        parser.error("--phase is available only for evaluate")
    if args.dry_run and args.command in {"profile", "tensorboard"}:
        parser.error("--dry-run is for commands that require a prepared dataset")
    log_dir = ROOT / "logs" / f"{stamp()}-{args.command}"
    log_dir.mkdir(parents=True)
    with (log_dir / "console.log").open("w", encoding="utf-8", buffering=1) as console, \
            (log_dir / "error.log").open("w", encoding="utf-8", buffering=1) as error:
        with redirect_stdout(Tee(sys.stdout, console)), redirect_stderr(Tee(sys.stderr, error, console)):
            try:
                execute(args, log_dir)
            except KeyboardInterrupt:
                print("Interrupted. An unfinished run can resume from its last complete checkpoint.", file=sys.stderr)
                return 130
            except (ValueError, FileNotFoundError, FileExistsError) as exc:
                print(f"V6 blocked: {exc}", file=sys.stderr)
                return 1
            except Exception:
                traceback.print_exc()
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
