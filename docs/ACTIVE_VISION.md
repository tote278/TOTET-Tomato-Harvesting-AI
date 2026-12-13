# Fruit-first Active Vision

The operator scans the cluster, selects one Laboro-ripe fruit, approaches it by hand and changes the viewing direction. Reconfirm identity and ripeness in the new frame. Look for the calyx and the individual stalk outward from that fruit. Record a reason when visibility is insufficient. Success on a crop does not count as reacquiring a fruit from another viewpoint.

![View sequence](figures/fruit-first.svg)

## Episode states and evidence

V6.2 LIVE reuses ActiveVisionEpisode V2. The operator-facing scan/lock steps establish the entity before entering the episode. Each request reserves an observation attempt. V2 budgets four attempts, 32 state-machine entries, 60 s monotonic elapsed episode time and 10 s per pending capture. Polling an existing request keeps its original timeout. STOP and OFFLINE_CANDIDATE_FOR_REVIEW are terminal. A blocked observation requires explicit new bound evidence within budget. [State machine](../harvest_ai/v2/active_vision.py)

![Decision states](figures/states.svg)

| Condition | Consequence |
|---|---|
| Lost fruit, changed target, unverified identity or consumed request | STOP. A different fruit needs a fresh selection. |
| Occlusion, missing stalk or multiple credible trace paths | Display the reason and request another view. A submitted ambiguous association is a STOP condition in V2. |
| Invalid depth, missing calibration or unbound geometry | Withhold 3D result. A fresh observation can satisfy the missing evidence. |
| Late capture, budget exhaustion or invalid clock | STOP. A late response cannot renew the deadline. |
| Valid offline evidence | A reviewable observation with identity and geometry references. |

Session ID scopes frame IDs. Timestamp, target ID, ROI transform, calibration ID and model digest bind each overlay to the acquisition. Scene revisions scope manual decisions and references to the corresponding scene snapshot. IoU tracking helps display continuity in nearby frames. It cannot prove the same physical fruit across large viewpoint changes. Preserve operator identity decisions, including rejection. [Revision store](../harvest_ai/v4/store.py) · [Live integration](../harvest_ai/v5_rgbd/live_v62.py)

## Observation modes

RGB-only screen replay exercises overlays and UI. A stereo camera pointed at a screen measures the screen surface. A real-fruit session needs synchronized left/right, aligned depth/XYZ, intrinsics, calibration, session/frame/time/target, model outputs, trace reasons and manual identity confirmation. The 28-view pilot is a collection plan; real-world cut-point accuracy remains UNKNOWN. The physical roadmap continues with tool clearance, authorized harvest and a new cluster scan.
