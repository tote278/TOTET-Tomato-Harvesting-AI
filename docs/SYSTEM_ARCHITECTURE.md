# System architecture

TOTET follows one selected ripe fruit through changing views of a cluster. A bounding box answers where to look. An individual pedicel mask answers which pixels may belong to that fruit’s stalk. A frame-bound depth measurement can place observed pixels in the camera frame. Each inference has its own acceptance criteria.

![System overview](figures/system.svg)

## From sensor to decision

| Stage | Input → product | Implementation |
|---|---|---|
| Capture | One stereo owner → timestamped frame bundle, intrinsics and optional XYZ | [Capture worker](../harvest_ai/v5_rgbd/capture_worker.py), [camera adapter](../harvest_ai/v5_rgbd/camera.py) |
| Search | RGB → three ripeness classes and boxes | [Detector](../harvest_ai/v5_rgbd/engine.py) |
| Select and observe | Operator choice → immutable fruit ID and observation request | [V2 episode](../harvest_ai/v2/active_vision.py), [live integration](../harvest_ai/v5_rgbd/live_v62.py) |
| Infer anatomy | Original pixels and ROI transform → per-model instance masks | [Dashboard workbench](../experiments/fruit_guided_pedicel_v6/research_dashboard.py), [checkpoint registry](../experiments/fruit_guided_pedicel_v6/checkpoints_v62.py) |
| Associate | Bound target and candidate parts → observed path or refusal | [V6.3 trace](../experiments/fruit_guided_pedicel_v6/adaptive_v63.py) |
| Measure | Valid aligned XYZ samples → local curve and supported tangent | [Geometry study](../experiments/fruit_guided_pedicel_v6/geometry_v62.py) |
| Record | Source, geometry, view and reviewer decision → revisioned evidence | [V4 store](../harvest_ai/v4/store.py), [V6.4 revision](../experiments/fruit_guided_pedicel_v6/revision_v64.py) |

![Software data flow](figures/data-flow.svg)

## Fusion boundary

Laboro owns the ripeness decision and initial target. V6 segmentation supplies geometry in its own namespace. V6 Pose can contribute only when a reviewed checkpoint exists. WUR detects structure and its two ROI pose models describe truss/leaf junctions. The crop CNN is an optional ripeness comparator. RGB-D carries units and validity. Fuse only records bound to the same session, frame, timestamp, target and transform. Keep model SHA, source pixels and scene revision for audit. A new view needs a new identity confirmation. A stale overlay, matching class name, high confidence or agreement of two networks cannot resolve a missing identity or depth binding. NMS runs within each detector’s task.

![Fusion](figures/fusion.svg)

Research gates emit review records. Physical verification of a tool envelope, hand–eye transform and authorization belongs to a later integration. `PROTOCOL_PENDING=true`, `READY_FOR_CUT=false`, `execution_authorized=false`. [Fusion implementation](../experiments/fruit_guided_pedicel_v6/fusion_v6.py)
