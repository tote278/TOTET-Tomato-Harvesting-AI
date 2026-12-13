# Troubleshooting by symptom

| Symptom | Check | Resolution |
|---|---|---|
| Dashboard is empty or reports “No research images” | Confirm current directory, image extension and `--images` | Use the included `docs/figures/demo` directory. The default private review intake is a separate download. |
| RGB displays but inference fails | Compare the expected run path and SHA in the model registry | Restore the correct weight and receipt. For WUR also restore its config-bound models. |
| Live ZED fails to acquire | Check the existing owner, USB connection and SDK Python binding | Stop the owning dashboard normally, wait for release, then use the existing launcher. Start with still images to isolate the UI. |
| Render FPS seems healthy while overlay lags | Compare capture, infer, render and source timestamps | Inspect result age, dropped frames and P95. A reused overlay can render between inferences. |
| Depth invalid or point jumps after cropping | Inspect calibration, resolution, left/right pairing, disparity sign and crop origin | Query the original left-frame pixel with the matching XYZ. Reject non-finite or stale data. |
| Fruit visible, pedicel refused | Read the mask-specific reasons, branch competition and crop boundary evidence | Seek a new optical view. Save a refusal if attachment remains ambiguous. |
| Correct multipart display, wrong exported mask | Rasterize the exported training geometry and compare it with the native union | Retain native components and isolate lossy conversions. |
| Training dry-run refuses dataset or checkpoint | Compare manifest, authorization/provenance flags, split groups and run configuration | Restore the matching r2 artifacts or prepare a separate authorized dataset. Preserve the original run. |
| CUDA unavailable or out of memory | Inspect torch build and device availability; compare reported peak allocation with total system VRAM | Use CPU for the still-image smoke. Reproduce measured V6 settings (640, batch 4, AMP) in the dedicated environment. |

[Windows commands](INSTALLATION.md) · [Understanding a trace refusal](ALGORITHMS.md) · [Quantization and host decode](EDGE_DEPLOYMENT.md)
