# Reproducing the Windows research workspace

## Read-only materials

The documentation, SVG diagrams, epoch CSV, checkpoint inventory and static example work directly from a clone. The repo also includes a small licensed RGB image. The original datasets, models, CUDA wheels, ZED SDK and sealed test images are private or upstream distributions. Obtain them from their owner/source. Use Windows x64 and PowerShell from the repository root.

## Python environments

The root requirements pin the earlier Laboro environment. For a separate Laboro setup:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

CUDA inference requires matching torch/torchvision CUDA wheels and a compatible driver. The measured V6 workspace used Python 3.12.4, torch 2.14.1+cu130, Ultralytics 8.4.192 and OpenCV 5.0.0. Retain the existing working environment on the research laptop. On a new machine install matching wheels from the approved distribution, then the V6 extras for ONNX, ONNX Runtime and TensorBoard. Use a separate environment for experimenting with package versions. [V6 extras](../experiments/fruit_guided_pedicel_v6/requirements-extra.txt) · [PyTorch installation](https://pytorch.org/get-started/locally/)

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -c "import cv2, torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, cv2.__version__)"
```

## Dataset preparation and checkpoint restoration

For Laboro obtain the little subset, including official COCO train/test annotations and their image directories, under `laboro_little/`. Inspect the layout using the script below. Run preparation only when the destination is new. Existing installations can go directly to validation.

```powershell
& $Python scripts/inspect_dataset.py
& $Python scripts/prepare_dataset.py --source laboro_little --output datasets/cherry_tomato
& $Python scripts/validate_dataset.py
powershell -NoProfile -ExecutionPolicy Bypass -File .\train.ps1 -CheckOnly
```

Restore authorized weights from the project owner to the relative paths in [artifacts.csv](evidence/artifacts.csv). Match SHA256 using `Get-FileHash -Algorithm SHA256`. For segmentation also restore the matching run’s `completed.json` alongside its weights directory: the registry validates the receipt and SHA before loading. For training or evaluation restore the matching private r2 dataset/manifest and pinned config. A pretrained upstream architecture alone cannot substitute for a project checkpoint. [WUR binding](../harvest_ai/configs/wur_end_to_end_v1.json) · [V6 runs](evidence/run-summary.json)

## Open a dashboard

```powershell
$V6 = 'experiments\fruit_guided_pedicel_v6'
& $Python "$V6\research_dashboard.py" --images docs/figures/demo --device cpu --port 8798
```

Open `http://127.0.0.1:8798/` in Cốc Cốc. The small example supplies RGB on page load. Running models requires the corresponding restored checkpoints. The private annotation workspace uses `/review` after restoring the version-matched review directory. To run V6.2 LIVE on the equipped research laptop, close any existing camera owner, run `.\START_TOMATO_V62_LIVE.bat`, then open `http://127.0.0.1:8796/`. Stop via the dashboard or Ctrl+C. Camera acquisition requires hardware, ZED SDK and matching Python bindings.

The root 47-test suite runs from the release alone. Research regressions that read private snapshots or manifests require the hydrated workspace. For example, the V6.4 operator-snapshot regression needs the source review version and its derived manifest.

## Training and resume entry points

The existing Windows batch wrappers use the workspace .venv. Inspect the recipe without starting epochs:

```powershell
& "$V6\TRAIN_V6.bat" --dry-run --dataset "$V6\dataset_v611_source_full_frame_r2" --experimental-source
```

For an approved new operator run, select the correct dataset and experimental flag in the same command. Removing `--dry-run` starts training. `RESUME_V6.bat` accepts the same variant arguments and needs an interrupted `last.pt` with optimizer state. A finished stripped checkpoint cannot resume optimization. `TENSORBOARD_V6.bat` opens the local event logs. `EVALUATE_V6.bat --phase validate` selects validation with the same dataset arguments. `EXPORT_V6.bat` is the ONNX/parity entry point for a properly bound run. Preserve the existing r2 directories. Training results, plots, checkpoints and console logs stay local. [Pipeline options and gates](../experiments/fruit_guided_pedicel_v6/pipeline_v6.py)

![Training workflow](figures/training.svg)
