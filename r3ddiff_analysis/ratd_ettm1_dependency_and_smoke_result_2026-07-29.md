# RATD ETTm1 Dependency And Smoke Result

Date: `2026-07-29`

User authorization: install the minimal dependency and start training. The
dependency install and smoke gates were executed. Full training was not launched
because the four-GPU validation-cost smoke showed that raw 100-sample,
50-step full validation would be days-scale and would exceed a reasonable
unconfirmed resource envelope.

## Dependency Change

Command:

```bash
uv pip install --python .venv/bin/python diffusers
```

Result:

- installed `diffusers==0.39.0`
- installed `importlib-metadata==9.0.0`
- installed `zipp==4.1.0`
- upgraded `safetensors` from `0.7.0` to `0.8.0`

RATD import then passed:

- `diffusers 0.39.0`
- `from main_model import RATD_Forecasting` OK

## Smoke Results

Post-dependency preflight:

- `r3ddiff_analysis/ratd_ettm1_preflight_2026-07-29_after_deps.json`
- status: `preflight_complete`

Post-dependency loader smoke:

- `r3ddiff_analysis/ratd_ettm1_loader_smoke_2026-07-29_after_deps.json`
- status: `loader_smoke_complete`
- no test dataset/loader instantiated

Post-dependency forward smoke:

- `r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29_after_deps.json`
- status: `forward_smoke_complete`
- forward loss: `0.9712955951690674`
- raw model sample shape: `(1,100,7,528)`
- converted sample shape: `(1,100,192,7)`
- target shape: `(1,192,7)`
- same-ensemble metrics computed successfully

## Four-GPU Train-Val Self-Test

Runner changes:

- added `train-val` command to `tools/run_ratd_matched_336_192.py`
- added a matched RATD subclass that syncs runtime device per DataParallel
  replica
- moved RATD's non-buffer `alpha_torch` to each replica device
- added a task wrapper so DataParallel can run both loss and sampling modes
- added progress/status JSON writing

Four-GPU smoke command:

```bash
.venv/bin/python tools/run_ratd_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729 \
  --device cuda:0,1,2,3 \
  --batch-size 4 \
  --val-batch-size 4 \
  --epochs 1 \
  --patience 1 \
  --validation-interval 1 \
  --max-rows 4 \
  --max-hours 0.5 \
  --progress-interval 1 \
  --confirm-long-run
```

Result:

- status: `validation_freeze_complete`
- no test access
- four-GPU DataParallel path completed
- selected epoch: `0`
- tiny-smoke validation CRPS: `51.71669828869048`
- checkpoint:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729/checkpoints/best_epoch_000.pth`
- checkpoint SHA256:
  `b5818223b9cd38631cacd14ccef4fd22c6feef0f4cff8f967ccfea6f9c160b2e`

This is a smoke artifact only. It is not a formal RATD baseline checkpoint.

## Full Training Gate

The four-GPU smoke processed only `4` validation rows and took about four
minutes from start to freeze. Full ETTm1 validation has `11329` rows. Even with
`val_batch_size=4`, one full validation pass would require about `2833` sampled
batches, each generating `100` samples over `50` diffusion steps. A direct
full-validation-per-epoch run is therefore likely days-scale.

Conclusion:

- dependency install: **done**
- matched forward smoke: **GO**
- four-GPU DataParallel mechanics: **GO**
- immediate full formal training with raw-CRPS full validation each epoch:
  **NO-GO without a revised/confirmed resource envelope**

Recommended next decision:

1. keep the strict validation raw-sample CRPS rule and authorize a much larger
   time budget plus validation sharding/resume work; or
2. change the RATD checkpoint-selection rule to a cheaper validation-only
   proxy such as validation diffusion loss, with raw validation sample CRPS run
   only for the final frozen checkpoint.

No test access, frozen-test sampling, post-hoc calibration, large artifact
relocation, or `paper/` work occurred.
