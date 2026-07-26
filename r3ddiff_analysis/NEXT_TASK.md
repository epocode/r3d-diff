# Next Task: Confirm Weather matched NsDiff frozen test

## Objective

Wait for explicit user confirmation before running Weather matched NsDiff
frozen-test sampling/scoring. Do not start Weather test access, downloads,
post-hoc calibration, other dataset test access, or any `paper/` work without
that confirmation.

## Completed Train/Validation Freeze

- Dataset: Weather.
- Run ID: `20260726T003405Z`.
- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`.
- Final status: `exit_code=0`, `reason=validation_freeze_complete`,
  `ended_at=2026-07-26T06:32:34Z`.
- Validation freeze:
  `validation_freeze.json`.
- Report:
  `r3ddiff_analysis/nsdiff_weather_train_val_result_2026-07-26.md`.
- Best validation epoch: `5`.
- Best validation metric: `val.crps=0.2912599742412567`.
- Validation history rows: `15`.
- Early stopping: true, patience reached `10/10`.
- Test access during train/validation: forbidden.
- Monitor job: `nsdiff-weather-trainval-20260726T003405Z`, outcome
  `complete`, notification outcome `complete`.

## Frozen Checkpoint Identity

- Run directory:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/runs/NsDiff4/Weather/w336h1s192/75ba9fc71da7be76d0ce5165b7725c35/`.
- `model.pth` SHA256:
  `19dcb2a13d8d5c126e83bd43d9e27658b1d5978fb2bed538a714881ffa627adf`.
- `cond_pred_model.pth` SHA256:
  `47c7c728beed0c626deb7864ac0d9378739fadfde9ec8e1fc94384ca45716a6b`.
- `cond_pred_model_g.pth` SHA256:
  `d7ce984513abb32a4aae6b29f1a4824d906ebdb273eed31ab2e03cf7dda8a22c`.
- `validation_history.jsonl` SHA256:
  `50bc48a662a74891e861157fb6cb212b9814cae49a61272affbf8efd1dd76778`.

## Frozen Test Protocol Requiring Confirmation

- Protocol file:
  `r3ddiff_analysis/nsdiff_weather_frozen_test_protocol_2026-07-26.json`.
- Current protocol status: `frozen_test_protocol_requires_confirmation`.
- `test_access_authorized=false`.
- Dataset: Weather.
- Data SHA256:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.
- NsDiff source: clean `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- Frozen settings: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`, seed `2021`.
- Test raw shape before conversion: NsDiff `(B,H,C,S)`.
- Project raw cache shape: `(B,S,H,C)`.
- Expected Weather test rows: `10348`.
- Expected part count at `part_rows=128`: `81`.
- Device: `cuda:0`.
- Batch size: `32`.
- Metrics from one raw ensemble:
  MSE, MAE, sample CRPS, D3U-style CRPS_SUM, PICP90.
- Scales: raw-to-raw only, `sum_scale=1.0`, `residual_scale=1.0`.
- Budget for confirmation: approximately `1--3 h`, hard stop proposal
  `3 h`; approximately `18--36 GiB`, hard stop proposal `40 GiB`.

## Command To Run Only After Confirmation

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py frozen-test \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z \
  --validation-freeze /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/validation_freeze.json \
  --seed 2021 \
  --batch-size 32 \
  --part-rows 128 \
  --score-chunk-size 64 \
  --device cuda:0 \
  --confirm-test-access
```

## Default Progress Command For Frozen Test

Use a concise batch/part coverage command, not GPU/process details by default:

```bash
RUN=/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z
while true; do
  clear
  /root/coding/Time-Series-Library/.venv/bin/python - "$RUN" <<'PY'
from pathlib import Path
import re
import sys
run = Path(sys.argv[1])
part_dir = run / "sample_part_cache" / "test_sample_parts"
parts = sorted(part_dir.glob("part_*.npz")) if part_dir.exists() else []
rows = 0
for part in parts:
    match = re.search(r"part_(\d+)", part.name)
    if match:
        pass
print(f"test parts: {len(parts)}/81")
print("expected rows: 10348")
done = run / "test_metrics_standardized.json"
print("metrics complete:", done.exists())
PY
  sleep 10
done
```

## Stop Conditions

- Source identity, dataset hash, frozen args, checkpoint path, or checkpoint
  hash mismatch.
- Auto-download attempt.
- CUDA/NVML failure; no CPU fallback.
- Raw output shape not convertible to `(B,S,H,C)`.
- Non-finite samples, targets, or metrics.
- Coverage mismatch.
- Test-time calibration or parameter change.
- Resource envelope exceeded.
