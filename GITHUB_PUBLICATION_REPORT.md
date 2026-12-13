# GitHub publication record · 13 December 2026

Destination: [tote278/TOTET-Tomato-Harvesting-AI](https://github.com/tote278/TOTET-Tomato-Harvesting-AI), private, branch `main`. The Windows workspace had no prior Git history or remote. Only specifically enumerated project source, safe configuration, documentation, figures and selected evidence are released. The publish operation leaves the original experiments and local checkpoints available to their owner.

## Contents

[English overview](README.md) · [Tổng quan tiếng Việt](README_VI.md) · [Research milestones](CHANGELOG.md) · [Release checkpoint](docs/CHECKPOINT.md)

| Engineering guides | Research and operation |
|---|---|
| [System architecture](docs/SYSTEM_ARCHITECTURE.md) | [Active Vision](docs/ACTIVE_VISION.md) |
| [Hardware](docs/HARDWARE_ARCHITECTURE.md) | [RGB-D geometry](docs/RGBD_GEOMETRY.md) |
| [Model architecture](docs/MODEL_ARCHITECTURE.md) | [Datasets and annotation](docs/DATASET_AND_ANNOTATION.md) |
| [Algorithms](docs/ALGORITHMS.md) | [Results and per-class metrics](docs/EXPERIMENTAL_RESULTS.md) |
| [Edge deployment](docs/EDGE_DEPLOYMENT.md) | [Installation](docs/INSTALLATION.md) |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | [Roadmap](docs/RESEARCH_ROADMAP.md) |
| [References](docs/REFERENCES.md) | [BibTeX](docs/references.bib) |

[Editable sources for all 13 diagrams](docs/figures/DIAGRAMS.md). Rendered SVGs:

1. [System](docs/figures/system.svg)
2. [Hardware connections](docs/figures/hardware.svg)
3. [Software and data flow](docs/figures/data-flow.svg)
4. [Training](docs/figures/training.svg)
5. [YOLO detector](docs/figures/detector.svg)
6. [YOLO11n-seg](docs/figures/segmentation.svg)
7. [Fruit-first observations](docs/figures/fruit-first.svg)
8. [Model fusion](docs/figures/fusion.svg)
9. [Skeleton tracing](docs/figures/tracing.svg)
10. [Stereo and XYZ](docs/figures/stereo.svg)
11. [ONNX to HEF](docs/figures/export.svg)
12. [Adaptive Pi scheduler](docs/figures/scheduler.svg)
13. [Episode states](docs/figures/states.svg)

## Checks and exclusions

The root tests (47), targeted offline regressions (27), Laboro dataset integrity and both the Laboro check-only and V6 source A Full training dry-run passed on the prepared machine. All 73 official Laboro test members were retained. Validation-only class metrics were collected for each of four SHA-verified segmentation weights. Historical training curves come from CSV, checkpoint metadata and TensorBoard. No new optimization epochs or HEF builds were run.

The staged export also passed the 47 root tests. The Cốc Cốc dashboard smoke used the release files and one RGB image (675×900). The still-image canvas rendered and the depth option was disabled. Gitleaks 8.30.1 and a targeted check for internal hosts, account paths, tokens, keys and device literals found no sensitive content in the selected files. Legacy CRLF source and trailing blank lines are preserved with other source bytes. The pinned WUR config digest matches the original.

The [checksum inventory](docs/evidence/artifacts.csv) includes 391 PT, five ONNX and nine HEF files, including historical epochs and repeated payloads. It excludes installed library fixtures and temporary pytest artifacts. Hashes identify byte content; they do not establish a redistribution grant.

| Omitted material | Reason |
|---|---|
| Raw Laboro, WUR and Roboflow images, protected tests and private review polygons | Upstream licensing, third-party imagery, annotation privacy and sealed evaluation |
| PT, ONNX, HAR, HEF, SDK installers, third-party wheels, dependencies | Separate distribution terms and large generated artifacts |
| Whole runs, TensorBoard event streams, device telemetry, raw stereo episodes and OS paths | Local-only artifacts with environmental or device metadata |
| Pi deployment helpers carrying internal access details, related maintenance tests and raw operational checkpoint | Internal topology and personal identifiers |
| Author metadata file and project license | Authorship details and grant of rights await owner confirmation |

The RGB example includes visible attribution, original URL, license and modifications. The telemetry screenshot is cropped to the instrument row. See [credits](docs/figures/ATTRIBUTION.md). The edge benchmark source is the operator’s 10 December handoff; raw Pi receipts stayed on the Pi.
