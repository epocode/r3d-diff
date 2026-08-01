# TEDM Four-Dataset Matched Protocol Preparation

Date: `2026-08-01`

## Status

The complete ETTm1, Weather, ECL and Traffic execution package is prepared and
tested without formal training or test access. Long execution is waiting for
one explicit confirmation of the complete continuous campaign envelope below.

## Frozen Method Mapping

| Dataset | Role | Official config source | Model | Effective batch | Optimizer steps |
| --- | --- | --- | --- | ---: | ---: |
| ETTm1 | paper dataset, matched horizon | `config/ettm1.yaml` | LinearNet | 256 | 1,560 |
| Weather | paper dataset, matched horizon | `config/weather.yaml` | UNet | 768 | 4,000 |
| ECL | out-of-paper extension | `config/custom.yaml` | UNet | 128 | 1,000 |
| Traffic | out-of-paper extension | `config/custom.yaml` | UNet | 128 | 1,000 |

ETTm1 and Weather preserve official optimizer, scheduler, EMA, batch and
gradient-accumulation settings. ECL and Traffic use the official custom
template unchanged except for frozen dimensions and feasible dataset paths.
Their results must remain explicitly labeled out-of-paper extensions.

The official ETTm1/Weather `past_k=8` is preserved without adding observed
look-back: nine copies of the first observed context point are prefixed to the
336 real context points. Thus the model retains its official shift convention,
but receives no 337th observation and no target step. ECL/Traffic follow the
custom template's `past_k=0` with one padding copy.

## Selection and Test Gate

Checkpoint selection uses minimum full-validation denoising loss under a fixed
validation noise seed. It does not sample test and does not use raw
probabilistic validation metrics to search checkpoints. The selected EMA
checkpoint is then frozen by SHA256 and receives exactly one complete raw
100-sample validation audit.

Frozen test is inaccessible until all of the following hold for that dataset:

1. validation freeze exists;
2. selected checkpoint SHA256 still matches;
3. complete raw 100-sample validation audit is recorded against that hash;
4. campaign-level test access and frozen-config confirmations are present.

All formal metrics are recomputed from the same raw ensemble. There is no
post-hoc calibration or test-time scale adjustment.

## Recovery and Identity

Training checkpoints contain model, EMA, optimizer, scheduler, CPU/CUDA RNG,
optimizer step and deterministic batch cursor. A restart from `latest.pt`
reproduced the same best checkpoint SHA256 in the ETTm1 protocol smoke.

Sampling uses one float32 part per query and a query-specific deterministic
seed. Every formal part binds dataset/split order, query index, exact target
and frozen checkpoint SHA256. Existing valid parts are loaded before sampling;
identity disagreement fails closed instead of overwriting the part.

Four 2-step train/validation smokes completed with formal protocol hash
`1895b38286dd0e45d243b588167938b17b4110ef429a8805ebddb81ddbf896a1`.
Each created model/EMA/scheduler checkpoints and a non-paper validation freeze.
Each smoke checkpoint then generated one checkpoint-bound 100-track H=192
validation part and was independently scored. Smoke freezes remain marked
`raw_validation_audit_complete=false` and cannot unlock formal test.

Final smoke checkpoint SHA256 values are ETTm1 `d3ee29db975713fcab90e5df84c2ef3672ec58041ff7510f0d7a527729448c15`,
Weather `256271960477149d6f34bed7c454cd708e7d84dfb1380dabf202cf17f711f2c5`,
ECL `b2f532fbe65ef0dea11078ae39d1d2c33dc0d362adb7e2c321da929556c5f137`
and Traffic `a68ab9586d51090f4fe482b4bf4b53b11680071b8e6825886a1daf18087feeb7`.
ETTm1 resume reproduced its exact final hash. The final smoke also found and
fixed first-run disk checking for a not-yet-created run directory.

## Measured Resources

| Dataset | Train batch probe | Peak train VRAM | One-query 100-track rollout | Raw val+test estimate |
| --- | ---: | ---: | ---: | ---: |
| ETTm1 | batch 128, `0.354 s` | `22.89 MiB` | `0.358 s` | `11.34 GiB` |
| Weather | batch 256, `0.876 s` | `2,655.37 MiB` | `4.996 s` | `23.17 GiB` |
| ECL | batch 128, `0.743 s` | `2,033.79 MiB` | `6.287 s` | `172.43 GiB` |
| Traffic | batch 128, `0.785 s` | `3,291.44 MiB` | `10.373 s` | `301.00 GiB` |

Linear extrapolation gives about 3.7 hours of training and 50.84 hours of raw
rollout. I/O, validation proxy passes, scoring, checkpointing and restart
margin raise the expected wall-clock envelope to 60-72 hours. The hard limit
is 96 hours.

Raw validation and test parts total approximately 507.94 GiB. The campaign is
limited to 550 GiB and stops if filesystem free space falls below 250 GiB.
Preparation observed 814 GiB available, so the envelope fits without moving,
deleting or compressing existing artifacts.

## Continuous Campaign Requiring Confirmation

- order: ETTm1, Weather, ECL, Traffic;
- per dataset: train/validation selector, freeze, raw validation audit, frozen
  test, same-ensemble scoring;
- exclusive RTX 5070, seed 2021, 100 samples, query batch 1, track chunk 100;
- expected 60-72 hours, hard stop at 96 hours;
- maximum 550 GiB new campaign data, minimum 250 GiB filesystem free;
- full test access is included but only after that dataset's validation audit;
- restart reuses exact checkpoints and parts;
- no CPU fallback and no post-hoc calibration;
- stop on CUDA/NVML, non-finite, identity, leakage, fairness, deadline or disk
  failure;
- QQ monitoring is disabled under the user's explicit exception for this
  server; PID, logs and atomic structured status remain mandatory.

Launcher:

```bash
/home/epoc/coding/TEDM/.venv/bin/python \
  tools/launch_tedm_four_dataset_campaign.py \
  --campaign-dir r3ddiff_analysis/tedm_matched_336_192/campaign_RUN_ID \
  --max-hours 96 --max-gib 550 --min-free-gib 250 \
  --confirm-four-dataset-long-run \
  --confirm-test-access \
  --confirm-raw-100-samples \
  --confirm-monitor-exception
```

This command must not be run until the user confirms the complete envelope.
