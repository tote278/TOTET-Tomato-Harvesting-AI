# Experimental results

## Locked V6 segmentation checkpoints

Historical full training on the laptop, evaluated during training on each variant’s own development validation set. Best epoch matches the recorded metrics in the checkpoint to its CSV row. Finished distributed checkpoints have stripped optimizer metadata. TensorBoard counts include the final evaluation step. Peak training GPU allocation is in MiB.

| Model | Epochs | Best matching epoch | Mask P | Mask R | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 | GPU MiB | TB steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A Full-frame | 100 | 86 | 0.618 | 0.588 | 0.585 | 0.487 | 0.588 | 0.442 | 1169 | 101 |
| A ROI | 42 | 22 | 0.617 | 0.534 | 0.569 | 0.444 | 0.568 | 0.427 | 1130 | 43 |
| B Full-frame | 24 | 4,5 | 0.268 | 0.247 | 0.278 | 0.220 | 0.280 | 0.237 | 1095 | 25 |
| B ROI | 24 | 4,5,6 | 0.329 | 0.238 | 0.302 | 0.254 | 0.296 | 0.251 | 1096 | 25 |

![Four loss curves](figures/loss.png)

![Validation curves](figures/validation.png)

![Box and mask AP at both threshold ranges](figures/average-precision.png)

[Per-epoch metrics](evidence/epochs.csv) · [Run settings, manifest and best/last hashes](evidence/run-summary.json)

## Per-class development validation

Fresh inference with four verified best weights on isolated validation-only inputs. Columns are precision, recall and average precision, reported separately for boxes and masks. AP50–95 averages thresholds 0.50 through 0.95 in steps of 0.05. The low confidence floor 0.001 retains the ranking for the PR curves. Operational decisions use a higher threshold. B has only six validation inputs per variant. Splits, units and support differ across rows, so these are descriptive comparisons.

| Model | Inputs | Class | Box P | Box R | Box AP50 | Box AP50–95 | Mask P | Mask R | Mask AP50 | Mask AP50–95 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Full-frame | 20 | fruit | 0.897 | 0.909 | 0.905 | 0.881 | 0.897 | 0.909 | 0.905 | 0.874 |
| A Full-frame | 20 | calyx | 0.437 | 0.486 | 0.414 | 0.276 | 0.437 | 0.486 | 0.420 | 0.195 |
| A Full-frame | 20 | pedicel | 0.517 | 0.375 | 0.433 | 0.300 | 0.517 | 0.375 | 0.448 | 0.271 |
| A ROI | 19 | fruit | 0.898 | 0.905 | 0.905 | 0.847 | 0.898 | 0.905 | 0.905 | 0.857 |
| A ROI | 19 | calyx | 0.492 | 0.306 | 0.349 | 0.153 | 0.449 | 0.278 | 0.342 | 0.139 |
| A ROI | 19 | pedicel | 0.869 | 0.391 | 0.499 | 0.318 | 0.774 | 0.348 | 0.455 | 0.287 |
| B Full-frame | 6 | fruit | 0.668 | 0.577 | 0.735 | 0.595 | 0.668 | 0.577 | 0.735 | 0.654 |
| B Full-frame | 6 | calyx | 0.050 | 0.014 | 0.063 | 0.049 | 0.050 | 0.014 | 0.054 | 0.039 |
| B Full-frame | 6 | pedicel | 0.076 | 0.143 | 0.036 | 0.016 | 0.076 | 0.143 | 0.029 | 0.013 |
| B ROI | 6 | fruit | 0.742 | 0.826 | 0.820 | 0.743 | 0.742 | 0.826 | 0.820 | 0.751 |
| B ROI | 6 | calyx | 0.000 | 0.000 | 0.057 | 0.016 | 0.000 | 0.000 | 0.036 | 0.018 |
| B ROI | 6 | pedicel | 0.040 | 0.069 | 0.087 | 0.048 | 0.040 | 0.069 | 0.087 | 0.033 |

[Unrounded replay metrics and loaded checkpoint graphs](evidence/class-validation.json)

## Target ownership across V6 versions

V6.2 used six common validation images with seven reference pedicels. At inference confidence 0.25 and NMS IoU 0.70, a predicted pedicel can overlap the correct reference yet have no continuous route to the selected fruit. All six proposed target links were refused.

| Mode | Pedicel TP / FP / FN | Mean IoU / Dice | Skeleton coverage at 2 px | Predictor P50 / P95 ms |
|---|---|---|---:|---|
| A Full | 2 / 1 / 5 | .250 / .267 | 21.4% | 15.30 / 16.56 |
| A ROI | 3 / 6 / 4 | .365 / .394 | 26.1% | 13.09 / 13.98 |
| B Full | 1 / 5 / 6 | .157 / .209 | 10.9% | 12.98 / 14.19 |
| B ROI | 1 / 2 / 6 | .134 / .169 | 4.5% | 13.32 / 14.25 |

[Unrounded V6.3 metrics](evidence/v63-development.json) · [V6.4 revision counts](evidence/v64-revision.json) · [Laboro validation](evidence/laboro-validation.json)

V6.3 simulated the target box from the reviewed fruit and compared the same 20 human-accepted triples from eight development images. With reviewed masks, full-frame tracing improved from **9/0/11 to 10/0/10** and fixed ROI from **7/0/13 to 8/0/12** (correct / wrong / refused). With model masks the following counts apply. Best available mask IoU and skeleton coverage include candidates that the tracer declined. Accepted-path coverage is zero throughout.

| Predicted input | Correct / wrong / refused | Clipped stalks | Expansion / full fallback calls | Best IoU / skeleton coverage | Pipeline P50 / P95 ms | GPU allocated MiB |
|---|---|---:|---|---|---|---:|
| Fixed A ROI | 0 / 0 / 20 | 9 | 0 / 0 | .164 / 14.8% | 24.5 / 160.4 | 122 |
| A Full | 0 / 0 / 20 | N/A | 0 / N/A | .103 / 9.6% | 20.9 / 67.8 | 101 |
| Adaptive ROI | 0 / 0 / 20 | 6 | 15 / 0 | .091 / 9.4% | 36.0 / 127.1 | 136 |
| Adaptive + optional Full | 0 / 0 / 20 | 6 | 15 / 18 | .091 / 9.4% | 51.9 / 246.9 | 136 |

Retaining 14/20 stalks inside the adaptive crop, up from 11/20, did not establish a continuous target-specific mask. Wrong attachments, broken calyces, incomplete stalks and credible branches deserve separate review. Zero accepted traces leaves precision among accepted traces undefined. These RTX pipeline timings exclude capture/render.

V6.4 measures **annotation proposals** on 35 development targets. Same-environment replay improved from 13 correct / 1 wrong / 21 refused to 15 / 1 / 19. Two short-stalk cases gained a correct anatomical proposal. One wrong association remained in a seed. An older V6.1.1 receipt gave 14 / 1 / 20; the replay difference remains unexplained. Cohort 24 stays NOT_EVALUATED. [Implementation and gates](ALGORITHMS.md)

## Laboro and the CNN

Laboro completed 50 logged epochs. The 58-image validation set gave the following box metrics. The crop CNN achieved validation macro-F1 0.8845, best epoch 7, training stopped at 15. In the **historical** matched-detection comparison, true ripe improved from 223/252 to 243/252 and macro-F1 from 0.8801 to 0.8972. Of 1,031 nonripe detections, false ripe increased from 32 to 40 (11 corrected, 19 introduced). Missed detector boxes are outside this paired denominator. One candidate near-duplicate limits scene independence.

| Class | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| All | .831 | .814 | .878 | .727 |
| Fully ripe | .879 | .870 | .899 | .769 |
| Half ripe | .814 | .751 | .844 | .715 |
| Green | .800 | .821 | .890 | .698 |

## Laptop live and Pi hardware

Windows V5.4, HD720 / NEURAL_LIGHT, real camera. RGB-D-only increased from 6.21 to 19.43 FPS, P95 from 197.2 to 66.5 ms. Full pipeline serial/latest gave 4.26/2.86 FPS and P95 256.1/436.6 ms. The 15 FPS full-pipeline goal **failed**. In the browser live experiment capture/process/render were 4.23/4.23/4.29 FPS serial versus 27.20/4.49/4.56 latest. P95 was 199.15 versus 298.50 ms with 587 dropped frames in latest mode. CPU 42.4/56.4%, GPU utilization 37/29%, RAM used 23,119/23,079 MiB; observed GPU memory 936 of 6,144 MiB. Host utilization and allocator-only inference peaks are different measurements.

![Pi throughput and latency](figures/pi-benchmark.png)

The Pi V5.3.3 live and V5.3.5–V5.3.6 replay results have different input paths and stage rates. Temperature, RSS, LCD, regression counts and raw receipt locations are in the [edge benchmark](EDGE_DEPLOYMENT.md). Published benchmark source is the 10 December 2026 handoff. V6 pose, real cut-point accuracy, independent tracing and V6 Hailo segmentation have no field score.

## Cases to inspect

| Observation | Outcome | Interpretation |
|---|---|---|
| External Roma size control, RGB | Laboro returned boxes in the saved inference | This exercises the detector and display. The sample has no reviewed depth or attachment. [Saved overlay](figures/laboro-inference.jpg) |
| Reviewed full-frame anatomy, development | V6.3 traced the correct pedicel in 10 of 20 targets | The upstream mask quality changes the attainable tracing result. [Reviewed-mask totals](evidence/v63-development.json) |
| Six common V6.2 validation images | One A ROI pedicel mask reached IoU 0.832, yet the target chain was refused | A good isolated stalk mask can lack a continuous, target-bound attachment. |
| Predicted masks, V6.3 cropped and full | All 20 rejected in every mode, including cases with retained ROI context | Inspect missing calyces, disconnected stalks and ambiguity as separate failure modes. [Trace conditions](ALGORITHMS.md) |
| V6.4 short touching stalk cases, development | Two new correct proposals and one retained error across 35 targets | The review workflow still needs explicit human acceptance. [Revision counts](evidence/v64-revision.json) |
| Synthetic XYZ with branch, occlusion or depth outliers | The geometry fixture suite exercises rejection and robust fitting | These controlled fixtures isolate the geometry behavior from camera error. [Fixture implementation](../experiments/fruit_guided_pedicel_v6/geometry_v62.py) |
