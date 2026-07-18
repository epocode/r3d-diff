# Next Task: Traffic Post-Intake Disposition

## Objective

Choose exactly one defensible route now that read-only intake proved the project `dataset/` contains only the already-seen Traffic CSV and a byte-identical ZIP copy.

This is a decision-only stage. Do not start training, sampling, extraction, downloading, or split changes.

## Decision Required

1. **Keep a future paper-level Traffic route:** name a genuine subsequent source for the same 862 sensors, or explicitly authorize a source-discovery/acquisition stage. The selected protocol requires 5,264 continuous new hours: 1,756 for fresh validation and 3,508 for sealed test.
2. **Proceed diagnostic-only on the current CSV:** accept that Traffic is excluded from paper-level formal comparison under the current data, and advance to trainer hardening plus bounded preflight for a better development-only model.

The local `traffic.csv`, its ZIP member, the backup repository copy, and any resplit of those bytes are not fresh sources.

## Evidence

- `r3ddiff_analysis/traffic_dataset_local_intake_2026-07-18.md`;
- direct and archived Traffic SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`;
- existing test-guided R3D exposure and complete D3U test evaluation;
- `r3ddiff_analysis/traffic_192_untouched_holdout_fairness_audit.md`.

## Prohibited In This Stage

- Do not launch diagnostic/full training, sampling, calibration, or baseline runs.
- Do not extract or duplicate `dataset/all_datasets.zip`.
- Do not browse for or download data until route 1 explicitly authorizes a dedicated source task.
- Do not rewrite, append, move, delete, compress, overwrite, or symlink dataset/experiment artifacts.
- Do not relabel existing bytes or results as untouched.
- Do not fall back to CPU after CUDA failure.

## Definition Of Done

- The selected route is recorded in `CURRENT_STATE.md` and `experiment_log.md`.
- Route 1 advances `NEXT_TASK.md` to one source-specific discovery/acquisition/integrity objective, with no training mixed in.
- Route 2 permanently records Traffic formal exclusion under current data and advances `NEXT_TASK.md` to diagnostic-trainer hardening and bounded preflight.
- Lightweight documentation is committed; no long job or large artifact is created.
