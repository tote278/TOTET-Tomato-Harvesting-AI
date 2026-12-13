# System diagrams

## 1. System architecture

```mermaid
flowchart LR
 L[Laboro ripeness] --> T[Lock one ripe fruit]
 T --> V[Reacquire identity]
 V --> A[V6 anatomy]
 A --> G[Bound RGB-D evidence]
 G --> R[Research review]
 R -. future integration .-> H[Authorized harvest and rescan]
```

## 2. Hardware connections

```mermaid
flowchart TB
 Z[ZED 2 stereo camera] -->|USB - laptop session| PC[RTX 3060 laptop]
 Z -->|USB - edge session| PI[Raspberry Pi 5]
 PI <-->|PCIe| N[Hailo-8L]
 PI -->|I2C| LCD[LCD 1602 monitor]
 PI <-->|LAN| B[Browser dashboard]
 PC --> SDK[ZED SDK and CUDA]
 PI --> CV[OpenCV native stereo]
```

## 3. Software and data flow

```mermaid
flowchart LR
 C[Single capture owner] --> F[Timestamp-bound frame]
 F --> I[Inference worker]
 F --> D[Depth and XYZ]
 I --> J[Frame-bound join]
 D --> J
 J --> U[Dashboard and episode evidence]
```

## 4. Training pipeline

```mermaid
flowchart LR
 S[Licensed source] --> O[EXIF and annotation checks]
 O --> H[Hash and parent grouping]
 H --> P[Frozen partitions]
 P --> Q[Review and quarantine]
 Q --> T[Train on admitted split]
 T --> V[Validation and checkpoint SHA]
```

## 5. YOLO detector

```mermaid
flowchart LR
 RGB[Letterboxed RGB] --> C[Conv and C3k2]
 C --> S[SPPF and C2PSA]
 S --> N[Multiscale neck]
 N --> B[DFL boxes]
 N --> K[Class scores]
 B --> D[Class-aware NMS]
 K --> D
```

## 6. YOLO11n instance masks

```mermaid
flowchart LR
 P[P3 P4 P5] --> H[Segment head]
 H --> K[Box and class scores]
 H --> C[32 coefficients per candidate]
 P --> B[32 prototype planes from P3]
 C --> M[Weighted sum per instance]
 B --> M
 K --> N[Select instance and crop mask]
 M --> N
```

## 7. Fruit-first views

```mermaid
flowchart LR
 Scan[Scan cluster] --> Lock[Lock ripe target]
 Lock --> Move[Operator changes viewpoint]
 Move --> ID[Review same physical fruit]
 ID --> ROI[Trace in target ROI]
 ROI -->|ambiguous| Move
 ROI -->|reviewable| Rec[Save episode]
```

## 8. Model fusion contract

```mermaid
flowchart TB
 L[Laboro - ripeness and target] --> Bind[Bind by session frame target and transforms]
 W[WUR - structural context] --> Bind
 A[V6 - fruit calyx pedicel masks] --> Bind
 C[CNN - optional ripeness control] --> Bind
 D[RGB-D - metric samples] --> Bind
 Bind --> E[Evidence with explicit abstention]
```

## 9. Fruit-guided tracing

```mermaid
flowchart LR
 F[Target fruit mask] --> C[Connected calyx contact]
 C --> P[Candidate pedicel instance]
 P --> S[Thin mask to skeleton]
 S --> G[Weighted pixel graph]
 G --> X[Trace observed centerline]
 G -->|crossing or competing path| R[Request reobservation]
```

## 10. Rectified stereo

```mermaid
flowchart LR
 LR[Left and right RGB] --> R[Rectify to common rows]
 R --> S[Disparity and consistency]
 S --> Q[Reproject with calibrated Q]
 Q --> V[Finite camera XYZ]
 V --> T[Sample observed skeleton]
 T --> U[Local tangent and uncertainty]
```

## 11. Edge model export

```mermaid
flowchart LR
 PT[Locked PyTorch weights] --> ON[Static ONNX]
 ON --> HAR[DFC parsed HAR]
 HAR --> INT[Calibration and quantized HAR]
 INT --> HEF[Compile for Hailo-8L]
 HEF --> RT[HailoRT VStreams]
 RT --> D[Host decode and parity check]
```

## 12. Adaptive edge scheduling

```mermaid
flowchart LR
 C[One capture worker] --> Q[Latest frame slot]
 Q --> S[SEARCH]
 S -->|ripe target selected| L[LOCK]
 L --> O[OBSERVE]
 O --> V[VERIFY]
 S --> N[Single NPU owner - Laboro]
 V --> D[Bidirectional full-frame SGBM]
 D --> R[ROI postcheck and XYZ]
 N --> U[Render bound results]
 R --> U
 O -->|STOP| X[Release owners]
```

## 13. Episode decision states

```mermaid
stateDiagram-v2
 [*] --> REQUEST_NEW_OBSERVATION
 REQUEST_NEW_OBSERVATION --> REQUEST_NEW_OBSERVATION: fresh view required
 REQUEST_NEW_OBSERVATION --> BLOCKED_DATA_OR_CALIBRATION: missing evidence
 BLOCKED_DATA_OR_CALIBRATION --> REQUEST_NEW_OBSERVATION: request within budget
 REQUEST_NEW_OBSERVATION --> STOP: identity failure or timeout
 REQUEST_NEW_OBSERVATION --> OFFLINE_CANDIDATE_FOR_REVIEW: complete offline evidence
 STOP --> [*]
 OFFLINE_CANDIDATE_FOR_REVIEW --> [*]
```
