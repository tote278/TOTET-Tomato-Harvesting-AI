# TOTET · Fruit-first vision for cherry tomato harvesting

[Tiếng Việt](README_VI.md) · [Experimental results](docs/EXPERIMENTAL_RESULTS.md) · [Run the offline dashboard](docs/INSTALLATION.md) · [Technical diagrams](docs/figures/DIAGRAMS.md)

TOTET investigates how a harvesting robot could identify one ripe, preferably elongated cherry tomato and verify **that fruit’s own pedicel** from a close view. Neighboring fruit, overlapping calyx lobes and the shared truss stalk can occupy the same target box. Detecting ripe fruit is already practical on these development images. Establishing stalk ownership remains the limiting step.

## Contents

[Research workflow](#research-workflow) · [Capabilities and evidence](#capabilities-and-evidence) · [Hardware and models](#hardware-and-models) · [Datasets and evaluation](#datasets-and-evaluation) · [Dashboard](#dashboard) · [Repository guide](#repository-guide) · [Research roadmap and citation](#research-roadmap-and-citation)

## Research workflow

```mermaid
flowchart LR
  Scan[Scan cluster] --> R[Select one ripe fruit]
  R --> L[Lock target ID]
  L --> V[Approach and confirm from another view]
  V --> T[Trace fruit to calyx to individual pedicel]
  T -->|occluded or competing path| V
  T --> G[Verify observed geometry in RGB-D]
  G --> H[Review evidence]
```

The operator moves the camera and confirms identity. Cropping the original frame can recover context at its boundaries; moving the camera can reveal a hidden attachment. A future physical cycle would verify point, tool clearance and authorization, harvest that fruit and rescan the cluster. No physical cutting protocol has been validated. `PROTOCOL_PENDING=true` · `READY_FOR_CUT=false` · `execution_authorized=false`.

## Capabilities and evidence

| Area | Status | Observation |
|---|---|---|
| Laboro ripeness and target selection | PASS, development validation | 58 images, box mAP50 0.878 and mAP50–95 0.727 |
| V6 segmentation training | PASS, four completed r2 runs | A Full mask AP50–95 0.442 overall; pedicel alone 0.271 in validation replay |
| Adaptive ROI | PASS, development retention | Fully retained visible stalks increased from 11/20 to 14/20 |
| Automatic fruit-to-pedicel tracing | FAIL to produce an accepted predicted trace | 0/20 accepted across four strategies. With reviewed full-frame masks the tracer found 10/20 |
| V6.4 annotation | PASS for revision/schema checks | 33 images touched, eight meet schema, zero new train/val admissions |
| Pi scheduler | PASS for reported hardware replay | 610.02 s soak, Laboro 7.41 FPS, stereo verification 2.47 Hz |
| Independent association, real 3D accuracy and optimized Pi live rate | UNKNOWN | No independent field score |
| Dedicated V6 Pose / V6 segmentation on Hailo | BLOCKED | Missing reviewed pose GT / hardware decoder-parity evidence |
| Hand–eye integration and authorized harvesting | PLANNED | No physical tool result |

## Hardware and models

The laptop connects a ZED 2 over USB to the ZED SDK and an RTX 3060 Laptop GPU (6 GiB). On the Raspberry Pi 5, OpenCV computes stereo disparity and XYZ, the PCIe Hailo-8L runs neural inference, and an I²C LCD 1602 shows status. The Pi uses one capture worker, a latest-frame slot and one NPU owner. The live baseline reached 3.24 full RGB-D FPS; the later scheduler numbers are from replay. [Hardware diagram](docs/HARDWARE_ARCHITECTURE.md) · [Edge benchmark](docs/EDGE_DEPLOYMENT.md)

| Model | Role in the system |
|---|---|
| Laboro YOLO11n | Detect fully ripe, half ripe and green fruit; supplies target candidates |
| V6 YOLO11n-seg | A ROI proposes fruit/calyx/pedicel instances, A Full provides context on demand. B Full and B ROI are comparisons |
| WUR Detect + two Pose models | Supply stem, truss peduncle and leaf petiole context |
| Crop CNN | Three-class ripeness comparison using detector crops |
| RGB-D geometry | Samples the observed skeleton and fits a supported local tangent in camera coordinates |

Each model retains its own class map, thresholds and digest. Session, frame, time, target and ROI transform bind the evidence. Shared geometry does not imply shared confidence. [Model architectures](docs/MODEL_ARCHITECTURE.md) · [Fusion and source map](docs/SYSTEM_ARCHITECTURE.md) · [RGB-D geometry](docs/RGBD_GEOMETRY.md)

## Datasets and evaluation

Laboro uses 231/58/73 images for training/validation/official test. WUR offers plant structure and six-landmark crops. The V6 source has 458 COCO images and no explicit fruit–stalk links. A source polygon, an AI-proposed association and a reviewer-verified relation carry different provenance. Native multipart geometry is preserved when a one-polygon export would add pixels. The 24-image independent cohort awaits evaluation. [Datasets and annotation](docs/DATASET_AND_ANNOTATION.md)

The four V6 runs used 640-pixel input, batch 4, mixed precision and early stopping. Variant-specific validation splits differ. The common-image comparison and reviewed-mask control separate missed segmentation from tracing failure. [Training curves, per-class precision/recall and AP](docs/EXPERIMENTAL_RESULTS.md) · [Exact hashes](docs/evidence/artifacts.csv) · [Tracing algorithm](docs/ALGORITHMS.md)

## Dashboard

![Real dashboard telemetry](docs/figures/dashboard.png)

The crop above is from the actual laptop dashboard. The example below is a saved Laboro inference overlay on an external Roma size-control photograph. It illustrates the detector output; the photograph has no reviewed fruit-to-stalk link or depth. Photo by Steffen Bauer, CC BY 4.0. [Image source and modifications](docs/figures/ATTRIBUTION.md)

<img src="docs/figures/laboro-inference.jpg" width="380" alt="Saved Laboro inference boxes on Roma tomatoes">

From the repository root in the prepared Windows environment:

```powershell
.\.venv\Scripts\python.exe experiments\fruit_guided_pedicel_v6\research_dashboard.py --images docs/figures/demo --device cpu --port 8798
```

Open `http://127.0.0.1:8798/` in Cốc Cốc. On the equipped laptop use `START_TOMATO_V62_LIVE.bat` for the ZED research mode at port 8796. [Installation, restoring models and operator commands](docs/INSTALLATION.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Repository guide

| Location | What to inspect |
|---|---|
| `scripts/`, `tests/`, `train.ps1` | Windows preparation, validation and operator training entry point |
| `harvest_ai/` | WUR structure, versioned evidence, Active Vision and ZED capture |
| `experiments/fruit_guided_pedicel_v6/` | Segmentation, tracing, pose protocol, annotation UI and training wrappers |
| `experiments/ripeness_yolo_vs_cnn/` | Crop classifier and paired comparison |
| `docs/evidence/`, `docs/figures/` | Shareable metrics, artifact hashes, diagrams and figure credits |

## Research roadmap and citation

Next experiments need blind independent links, verified multi-view fruit observations, quantitative 3D references and reviewed pose labels. The Pi raw benchmark resides on the private edge system; this publication identifies the operator handoff as its source. [Active Vision protocol](docs/ACTIVE_VISION.md) · [Roadmap](docs/RESEARCH_ROADMAP.md) · [Milestones](CHANGELOG.md)

Cite *TOTET · Fruit-first vision for cherry tomato harvesting* with the repository revision and date accessed. Project contributors are credited collectively as TOTET pending verified author metadata. Dataset creators, scientific authors and upstream software maintainers are acknowledged in the technical bibliography. Publication of this research snapshot does not establish a separate code or model license. [References](docs/REFERENCES.md) · [BibTeX](docs/references.bib) · [Publication record](GITHUB_PUBLICATION_REPORT.md)
