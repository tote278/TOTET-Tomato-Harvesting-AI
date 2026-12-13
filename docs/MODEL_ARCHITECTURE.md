# Models, heads and anatomical semantics

| Term | Meaning | Evidence relevant to this project |
|---|---|---|
| Fruit / quả | Individual fruit body | Laboro box, V6 mask |
| Calyx / đài | Sepals at the fruit attachment | V6 instance |
| Pedicel / cuống riêng | Stalk of one fruit | V6 instance and target-specific trace |
| Peduncle / cuống chùm | Supporting stalk of the truss | WUR context |
| Petiole / cuống lá | Leaf stalk | WUR context |
| Main stem / thân chính | Plant’s main structural axis | WUR context |

## Laboro and crop CNN

Laboro is a YOLO11n detector. The backbone uses strided Conv, C3k2 blocks, SPPF and C2PSA. The multiscale neck upsamples, concatenates and refines features. Detect predicts box distributions and class scores on three scales. The predictor converts oriented RGB to letterboxed 640 input, scales pixels to the network range, decodes predictions and maps boxes back to source pixels. Operational defaults use confidence 0.25 and NMS IoU 0.70. Output is an xyxy box, class and score. IDs 0/1/2 mean `l_fully_ripened`, `l_half_ripened`, `l_green`. The prefix denotes little tomato. [Detector graph](figures/detector.svg) · [Laboro implementation](../harvest_ai/v5_rgbd/engine.py)

The CNN takes a fruit crop padded with 114 to preserve aspect ratio at 96×96. Three Conv–BatchNorm–ReLU–MaxPool stages have 24, 48 and 96 channels. Global average pooling feeds a three-way linear classifier (53,283 parameters). Training used labelled box crops, weighted cross-entropy, AdamW at 0.001, batch 128, from scratch. At inference the detector still supplies the crop. Macro-F1 improved on paired matched detections but false-ripe errors increased. Laboro retains ripeness authority. [CNN source](../experiments/ripeness_yolo_vs_cnn/core.py) · [Results](EXPERIMENTAL_RESULTS.md)

## WUR detector and two pose heads

The YOLO11n detector localizes tomato, main stem, peduncle and petiole. Each eligible structural box is padded by 15% and passed to the corresponding YOLO11n-pose network. Transform its six landmark predictions back to source coordinates before association. The frozen config uses detect confidence 0.50, pose 0.25, NMS 0.70 and landmark score 0.50, association IoU 0.30 and separation margin 0.15. The V5 research overlay caps compute per part. Tomato observations carry no ripeness class here.

| ROI | Six source landmark names, serialized order |
|---|---|
| Peduncle | Mtop, JP, Mdown, Pd_end, edge, Pd |
| Petiole | Mtop, JP, Mdown, Pd, edge, Pd_end |

Mtop/Mdown describe main-stem context on opposite sides of the labelled junction, JP the junction, and the remaining labels describe part geometry under the source convention. Interpret edge, Pd and Pd_end in the context of their original ROI. Absolute anatomical meaning beyond the source labels and safe cut semantics are unverified. WUR uses greenhouse truss structures. A petiole or peduncle endpoint cannot identify the individual pedicel for a selected cherry tomato. [Frozen parameters](../harvest_ai/configs/wur_end_to_end_v1.json) · [Source mappings](../harvest_ai/configs/source_mappings.json)

## V6 instance segmentation

All four loaded heads are YOLO11n-seg, Ultralytics 8.4.192. Backbone layers 0–10 are Conv, Conv, C3k2, Conv, C3k2, Conv, C3k2, Conv, C3k2, SPPF and C2PSA. Layers 11–22 upsample and concatenate lateral features, refine them with C3k2, then downsample and concatenate to reconstruct three detection scales. Layer 23 is Segment. The unfused graph has 2,858,137 parameters, strides 8/16/32, 32 coefficients per detection and 64 intermediate prototype features at nano width. The prototype branch outputs 32 shared masks. Their per-instance weighted sum gives mask logits. Apply sigmoid/threshold and crop or align to each retained box in source coordinates.

![Segmentation architecture](figures/segmentation.svg)

Training optimizes box localization, class BCE, distribution focal loss and foreground instance mask loss from the reconstructed cropped logits. Class and localization heads share the multiscale features. The sem_loss column is zero in these receipts. All variants used 640, batch 4, CUDA AMP, workers 0, seed 42, max 100 epochs and patience 20. No geometric augmentation in the locked recipe, overlap_mask false and mask_ratio 2. A uses source annotations. B uses a smaller automatically screened subset. ROI inputs are resampled target crops. A Full and A ROI serve complementary roles. B is an ablation. [Exact graphs and per-class metrics](evidence/class-validation.json) · [Splits and results](EXPERIMENTAL_RESULTS.md)

## Pose research

P1 is a reviewer-selected 2D harvest candidate on a visible individual pedicel, P2 is its attachment to the calyx, P3 is the opposite fruit pole in anatomical coordinates. P2→P1 gives a projected stalk direction if both are localized. K1–K4 is a separate research representation: fruit centre, calyx centre, visible junction along the same pedicel, visible junction with its supporting structure. Do not convert between these schemas implicitly. Mark visibility 2 for visible, 1 for a partially occluded but independently locatable point, 0 for unlocatable/absent (null coordinates), null for an undecided draft. Export requires native pixels, image binding, reviewer acceptance and frozen split. The Roboflow archive supplies no keypoint GT. A dedicated V6 pose checkpoint remains BLOCKED. [Pose exporter](../experiments/fruit_guided_pedicel_v6/pose_v6.py) · [K schema](../experiments/fruit_guided_pedicel_v6/V611_K_KEYPOINT_RESEARCH.schema.json)
