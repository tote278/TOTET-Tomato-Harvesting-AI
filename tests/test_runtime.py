import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_training_defaults_and_dry_run():
    from train import parse_args, training_options
    args = parse_args(["--dry-run"])
    options = training_options(args, "cpu")
    for key, value in dict(epochs=100, batch=8, imgsz=640, patience=20, seed=42, workers=0,
                           task="detect", save=True, plots=True, deterministic=True, device="cpu").items():
        assert options[key] == value
    assert args.model == "yolo11n.pt"


def test_resume_uses_exact_checkpoint_and_forced_windows_workers(tmp_path):
    from train import parse_args, training_options
    path = tmp_path / "last.pt"
    path.touch()
    args = parse_args(["--resume", str(path), "--batch", "4"])
    options = training_options(args, "cpu")
    assert options["resume"] == str(path.resolve())
    assert options["workers"] == 0
    assert options["batch"] == 4
    assert "epochs" not in options  # checkpoint supplies run schedule


def test_nonexistent_resume_does_not_fall_back_to_other_runs(tmp_path):
    from train import parse_args, training_options
    args = parse_args(["--resume", str(tmp_path / "missing.pt")])
    with pytest.raises(ValueError, match="checkpoint"):
        training_options(args, "cpu")


@pytest.mark.parametrize("flags", [["--epochs", "0"], ["--batch", "0"], ["--imgsz", "-1"]])
def test_invalid_training_arguments(flags):
    from train import parse_args
    with pytest.raises(SystemExit):
        parse_args(flags)


def test_device_auto_cpu_and_bad_cuda():
    from runtime import resolve_device
    cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert resolve_device("auto", cpu_torch) == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("0", cpu_torch)


def test_device_auto_cuda_and_explicit_cpu():
    from runtime import resolve_device
    cuda_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1))
    assert resolve_device("auto", cuda_torch) == "0"
    assert resolve_device("cpu", cuda_torch) == "cpu"
    with pytest.raises(ValueError, match="device"):
        resolve_device("3", cuda_torch)


def test_metrics_uses_actual_class_ids_and_reports_missing_class():
    from runtime import metrics_report
    box = SimpleNamespace(ap_class_index=[0, 2], class_result=lambda i: [(0.1, 0.2, 0.3, 0.4), (0.7, 0.8, 0.9, 1.0)][i])
    metrics = SimpleNamespace(box=box, results_dict={"metrics/mAP50(B)": .6}, speed={"inference": 2.0})
    report = metrics_report(metrics, {0: "l_fully_ripened", 1: "l_half_ripened", 2: "l_green"})
    assert report["per_class"]["l_green"]["precision"] == .7
    assert report["per_class"]["l_half_ripened"]["precision"] is None
    assert report["per_class"]["l_half_ripened"]["status"] == "UNKNOWN"


def test_log_captures_stderr_and_traceback(tmp_path):
    from runtime import logged
    with pytest.raises(RuntimeError):
        with logged(tmp_path / "run.log"):
            print("started")
            print("warning", file=sys.stderr)
            raise RuntimeError("synthetic failure")
    text = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert all(part in text for part in ("started", "warning", "Traceback", "synthetic failure"))


def test_predict_rejects_wrong_model_classes():
    from runtime import verify_model_names
    with pytest.raises(ValueError, match="classes"):
        verify_model_names({0: "person"})


def test_dry_run_never_constructs_model(monkeypatch, tmp_path):
    import train
    from dataset import ROOT
    monkeypatch.setattr(train, "validate_dataset", lambda _: {"status": "PASS"})
    import ultralytics
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run attempted to construct a model")
    monkeypatch.setattr(ultralytics, "YOLO", forbidden)
    assert train.main(["--dry-run", "--project", str(tmp_path), "--data", str(ROOT / "datasets/cherry_tomato/data.yaml")]) == 0


def test_evaluation_writes_metrics_with_installed_ultralytics_api(tmp_path):
    from evaluate import evaluate_model
    from ultralytics.utils.metrics import DetMetrics
    names = {0: "l_fully_ripened", 1: "l_half_ripened", 2: "l_green"}
    class Model:
        def __init__(self):
            self.names = names
        def val(self, **options):
            # Real DetMetrics has no save_dir in the pinned package.
            return DetMetrics(names=self.names)
    evaluate_model(Model(), tmp_path / "data.yaml", "test", tmp_path / "eval", 640, 8, "cpu")
    evaluate_model(Model(), tmp_path / "data.yaml", "test", tmp_path / "eval", 640, 8, "cpu")
    assert len(list((tmp_path / "eval").rglob("metrics.json"))) == 2


def test_resume_preserves_batch_and_imgsz_if_unspecified(tmp_path):
    from train import parse_args, training_options
    path = tmp_path / "last.pt"
    path.touch()
    options = training_options(parse_args(["--resume", str(path)]), "cpu")
    assert "batch" not in options and "imgsz" not in options


def test_new_logger_handlers_are_restored_when_log_closes(tmp_path):
    import io
    import logging
    from contextlib import redirect_stdout
    from runtime import logged
    logger = logging.getLogger("pipeline_test_created_inside_log")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    console = io.StringIO()
    with redirect_stdout(console):
        with logged(tmp_path / "first.log"):
            handler = logging.StreamHandler(sys.stdout)
            logger.addHandler(handler)
            logger.info("during")
        assert handler.stream is console
        logger.info("after")
    logger.removeHandler(handler)
    assert "after" in console.getvalue()
