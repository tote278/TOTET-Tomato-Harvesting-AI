# Project instructions

- Scope is building, checking and repairing the Windows training pipeline. Do not start training by default, even for one epoch. Use unit tests, dataset validation, CLI `--dry-run` / `-CheckOnly` and inference-only smoke checks. Starting training requires a later explicit user instruction.
- Do not run agents to monitor epochs or continuously analyze training logs. The user operates training independently from PowerShell and does not need Codex open.
- Keep `laboro_little/` unchanged. Publish prepared data separately; never overwrite an existing prepared dataset automatically.
- Current detection classes are exactly `l_fully_ripened`, `l_half_ripened`, `l_green`. The `l_` prefix means little tomato, not leaf. No leaf detection claims or invented leaf labels.
- Respect EXIF orientation: source annotation coordinates refer to displayed/oriented images. Validate dimensions after transpose.
- Keep the 73-image official test membership intact. Report limits of filename-derived scene groups and hash duplicate checks honestly.
- Pipeline operation must remain independent of Codex, VS Code and external tracking services. Persist local checkpoints, metrics, plots and console/error logs.
- Verification: `python -m pytest tests -q`; `python scripts/validate_dataset.py`; `powershell -NoProfile -ExecutionPolicy Bypass -File .\train.ps1 -CheckOnly`. The last command never trains.
