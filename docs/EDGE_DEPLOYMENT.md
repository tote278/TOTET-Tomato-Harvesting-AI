# Raspberry Pi 5 and Hailo-8L

## Export and host boundary

![Export pipeline](figures/export.svg)

Lock PyTorch weights, class order, input preprocessing and output definitions. Export a static FP32 ONNX and compare boxes/masks or keypoints on matched development samples. Parse to a Hailo archive (HAR), calibrate activations with representative allowed development inputs, quantize to INT8 and compile for the 8L target. HailoRT binds the compiled HEF to input/output VStreams. Check tensor layout, quantization scales, zero-points and decoder placement. The host must undo letterboxing before using sensor pixels. Exact artifact hashes are in the [inventory](evidence/artifacts.csv).

WUR staging used DFC 3.34.0, Model Zoo v2.19.0 and HailoRT/driver/firmware 4.24.0 in the recorded tests. Detection can use a configured HEF NMS output; raw heads need host DFL box decoding, scores and per-task NMS. WUR Pose needs the proper keypoint decode and visibility scores. Six-validation-input blocking runtime calls averaged 22.781 ms (detect), 21.932 ms (peduncle) and 21.882 ms (petiole). Transfer/inference is included; preprocessing, configuration and decoder time are excluded. A 104-image validation diagnostic compared FP32 controls and INT8 outputs. Repeatability/numerical equivalence failed the tested criterion. End-to-end structural accuracy and approval of INT8 remain unresolved.

V6 segmentation currently has a synthetic decoder check for tensors [1,39,8400] and [1,32,160,160] at 640. After per-class NMS, retained coefficient vectors combine the prototype masks before spatial reversal. A three-keypoint V6 pose contract has a dense [1,14,8400] fixture. Neither fixture measures HEF parsing, on-chip inference or real-mask parity. V6 Segmentation HEF deployment is BLOCKED.

## Scheduler and shutdown

![Edge scheduler](figures/scheduler.svg)

The Pi handoff describes SEARCH → LOCK → OBSERVE → VERIFY, one NPU owner with a persistent model runtime, one capture worker and a latest-frame slot. Dropping intermediate frames limits backlog. Expensive stereo verification is sampled less frequently. Preserve the source time of every result; a cached depth image has its own age. STOP closes resources through their owner. V5.3.6 reported zero restarts and 1,632/1,632 successful LCD I²C transactions.

| Stream metric | Numerator |
|---|---|
| Capture FPS | Input or replay frames delivered |
| Laboro FPS | Detector inferences completed |
| Depth Hz | Fresh depth maps produced |
| VERIFY Hz | Verification operations completed, including associated stereo when requested |
| Render FPS | Frames displayed, possibly with reused overlays |

## Hardware and replay benchmark

Figures below are from the **operator’s 10 December 2026 checkpoint handoff**. Raw Pi files were not independently re-read in this release. Evidence locations relative to the private Pi workspace are `reports/V535_EDGE_OPTIMIZATION.md`, `reports/V536_ADAPTIVE_SCHEDULER_INTEGRATION.md`, `logs/v533/VGA-full-301.json`, `logs/v535/verified/results.json`, `logs/v536/soak/{summary.json,telemetry.jsonl,frames.jsonl}`, `logs/v536/regression.txt` and `zed_stereo/README.md`.

| Version and input | Throughput | Latency P50 / P95 | Other observations |
|---|---|---|---|
| V5.3.3 real camera | Full RGB-D + Hailo 3.24 FPS | Unreported | 301 s |
| V5.3.5 VGA replay, before → after | Processing 3.18 → 8.82 FPS. Depth 3.18 → 2.91 Hz | 307 / 355 → 31.31 / 302.52 ms | 81/81 geometry ROI parity. Rejected narrow strip ΔXYZ up to 0.792 m. 31 regression PASS. |
| V5.3.6 replay on actual Pi and 8L | Capture 14.99 FPS, Laboro 7.41 FPS, stereo ROI/VERIFY 2.47 Hz | Loop 37.47 / 274.87 ms, VERIFY 262.49 / 290.89 ms | 610.02 s soak. 26 regression PASS. |

Median CPU use was 1.38 cores. RSS was 225.79–227.50 MiB, Pi temperature 52.35–59.50 °C and Hailo temperature 49.51–54.97 °C. Full-frame bidirectional StereoSGBM retained disparity context while postchecks and XYZ projection used the ROI. Optimized camera-live throughput, field pedicel geometry and cut accuracy remain UNKNOWN.

![Throughput and latency by stage](figures/pi-benchmark.png)

[Machine-readable handoff measurements](evidence/pi-operator-handoff.json)
