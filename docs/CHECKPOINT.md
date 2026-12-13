# Publication checkpoint · 13 December 2026

The Windows research snapshot contains Laboro ripeness detection, WUR structural context, the CNN comparison, the V2 observation episode, ZED dashboard, four completed V6 segmentation runs and dataset revision V6.4. Release metrics and digests are in [experimental results](EXPERIMENTAL_RESULTS.md) and the [artifact inventory](evidence/artifacts.csv). The private operational checkpoint and raw logs remain in the owner’s workspace.

| Check | Status | Evidence |
|---|---|---|
| Windows pipeline | PASS | 47 root tests, dataset validation and training check-only |
| V6.3 trace / V6.4 refinement / geometry / V6.2 LIVE regression selection | PASS | 27 tests on the hydrated Windows workspace |
| Segmentation checkpoint identity | PASS | Both best and last digest for each of four runs, plus args, completion, inputs and metrics CSV |
| Dataset refinement | BLOCKED for new training data | Eight schema-complete records, zero new eligible train/val |
| Predicted tracing | FAIL for accepted end-to-end target on this cohort | All four strategies refused all 20 |
| Pi V5.3.6 | PASS for handoff-reported replay | 610.02 seconds; local re-verification of raw Pi logs UNKNOWN |
| Independent accuracy, physical cut and post-optimization Pi live throughput | UNKNOWN | No qualifying measurement in this release |
| V6 Segmentation HEF | BLOCKED | Decoder fixtures only |
| Physical harvest cycle | PLANNED | Requires verified identity, geometry, calibration and protocol |

`PROTOCOL_PENDING=true` · `READY_FOR_CUT=false` · `execution_authorized=false`. [Publication checks](../GITHUB_PUBLICATION_REPORT.md)
