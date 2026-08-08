# TEDM SDE versus deterministic ODE validation diagnostic

Date: `2026-08-02`

Status: complete, bounded validation-only diagnostic. This is
`diagnostic/non-paper-level` evidence. It does not replace the formal raw SDE
results and must not enter the probability comparison-unit denominator.

## Identity and isolation

- Official source: clean `/home/epoc/coding/TEDM` commit
  `1d65888cc1ead587f738a0081a150d3c15d97b17`.
- Official `training/sampler.py` SHA256:
  `5d37d9ac0deeb0432c8757945d0f878f214c73a7f0b94bddef6169464949bb3f`.
- Formal matched protocol SHA256:
  `1895b38286dd0e45d243b588167938b17b4110ef429a8805ebddb81ddbf896a1`.
- ETTm1 and Weather checkpoint and train-only scaler hashes matched their
  validation freezes before inference.
- The diagnostic parser has no split or test option. It calls the existing
  train+validation-truncated loader directly, and every result records
  `test_accessed=false`.
- Existing SDE validation parts were opened read-only; no SDE part was
  regenerated. ODE outputs were written to a separate ignored diagnostic
  root. No formal checkpoint, freeze, metrics, result or protocol file was
  modified.

The frozen query rule was fixed before reading outcomes: 512 evenly spaced
validation indices from `numpy.linspace`, including both endpoints. Exact
indices are stored in each `query_plan.json`. Query-plan SHA256 values are
`c11cdf8b8d6d1ffcb27511740b3fc0da14258952176daadb68a6064426612851`
for ETTm1 and
`e6613abe55c6016ff935efc78cda6a7d755e101c408e2dc3d9926c279907def5`
for Weather.

## Inference semantics

Both paths use the selected EMA checkpoint, the official TEDM sampler, the
same validation contexts and targets, `backward=true`, `clamp=true`, and the
already frozen exact-zero neutral-scale guard.

- SDE: official stochastic Euler-Maruyama branch, 100 raw tracks. The
  existing formal parts are reused, so its MSE, MAE, sample CRPS and
  CRPS_SUM all come from one unchanged raw ensemble.
- ODE: official deterministic probability-flow ODE Euler branch,
  `deterministic=true`, one trajectory. Only MSE/MAE apply. Treating that one
  trajectory as a probability ensemble would be metric substitution and was
  not done.

The final runs match official deterministic evaluation batching from
`Trainer.evaluate()`: ETTm1 uses 128 queries and Weather uses 256 queries per
batch. A preliminary Weather batch-1 attempt was stopped after nine durable
parts when its serial runtime exceeded the initial short estimate. A batch-16
benchmark and result were retained as sensitivity/provenance only. On the nine
common queries, batch-1 versus batch-16 predictions had maximum absolute
difference `0.01842698`; therefore only the official-batch results below are
authoritative for this diagnostic.

## Results

| Dataset | Coverage | SDE MSE | SDE MAE | ODE MSE | ODE MAE | ODE change MSE / MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 512 / 11,329 | 1.864527 | 1.002593 | 0.705305 | 0.553166 | -62.17% / -44.83% |
| Weather | 512 / 5,079 | 1.199897 | 0.763388 | 0.922673 | 0.563491 | -23.10% / -26.19% |

The reused SDE subset probability metrics are:

| Dataset | sample CRPS | CRPS_SUM | mean sample std |
| --- | ---: | ---: | ---: |
| ETTm1 | 0.816201 | 0.598403 | 0.543142 |
| Weather | 0.667961 | 0.846589 | 0.249237 |

The subset SDE point/CRPS metrics closely track the full validation metrics,
so the uniform subset is not showing an obvious favorable slice. Independent
streaming reaggregation reproduced ODE MSE/MAE exactly and SDE values within
`5.6e-9`; every ODE target exactly matched the corresponding frozen SDE part
target.

Final ODE sampling took `1.46 s` for ETTm1 and `10.29 s` for Weather, excluding
identity checks and SDE reads. The whole diagnostic artifact root is about
`63 MiB`.

## What explains the paper/reproduction gap

Inference rule is a material factor: deterministic ODE sharply improves both
datasets relative to the 100-track SDE ensemble mean. It is not the whole
explanation. The official repository config and result table use
`window=96`, `horizon=96`, and `deterministic=true`; its corrected H=96 rows
are ETTm1 `0.4596/0.4288` and Weather `0.2711/0.2802` MSE/MAE. The current
diagnostic instead uses the frozen project protocol `336 -> 192`, project
validation splits and validation-selected checkpoints. Those H=96 test rows
are targets, not protocol-matched baselines, and no direct win/loss claim is
made from them.

Even after switching only the inference equation, H=192 validation ODE remains
well above the official H=96 rows. The residual gap therefore combines at
least forecast horizon/context, split/data-pipeline identity, checkpoint
selection and training at the changed sequence length. ECL and Traffic add a
larger extrapolation: TEDM ships no configs or paper rows for them, so their
custom UNet templates do not inherit dataset-specific evidence from the
paper.

## Disposition recommendation

Do **not** resume ECL/Traffic unchanged. Also do **not** change the formal
probability protocol to deterministic ODE: one ODE trajectory cannot supply
the frozen raw 100-sample probability semantics, CRPS or CRPS_SUM, and it
cannot replace the completed ETTm1/Weather SDE rows.

The preferred disposition is to terminate the paused ECL/Traffic campaign
under its current deadline while preserving the ECL checkpoint and `144/2441`
validation parts. Evidence:

1. ODE confirms that SDE sampling is a major source of point degradation, so
   continuing the same raw SDE rule is unlikely to close the paper gap.
2. ODE still leaves a large gap, so an inference-only protocol change would
   not validate the `336 -> 192` reproduction.
3. ECL/Traffic are unsupported out-of-paper extensions, with weaker transfer
   justification than ETTm1/Weather.
4. Completing them would produce protocol-matched negative baseline evidence,
   but not evidence likely to improve the comparison table; that benefit does
   not justify silently consuming the remaining campaign budget.

If complete four-dataset negative-baseline coverage is valued more highly than
compute efficiency, resuming from ECL part 144 remains technically possible,
but it should require a new explicit user decision and resource deadline. It
must not be described as resuming the old campaign unchanged.

## Commands

Final ETTm1 command:

```bash
/home/epoc/coding/TEDM/.venv/bin/python tools/run_tedm_sde_ode_validation_diagnostic.py \
  --dataset ETTm1 \
  --formal-run-dir r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/ETTm1/seed_2021 \
  --output-dir r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02/ETTm1_official_batch \
  --queries 512 --ode-batch-size 128 \
  --confirm-bounded-validation-diagnostic
```

Final Weather command:

```bash
/home/epoc/coding/TEDM/.venv/bin/python tools/run_tedm_sde_ode_validation_diagnostic.py \
  --dataset Weather \
  --formal-run-dir r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/Weather/seed_2021 \
  --output-dir r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02/Weather_official_batch \
  --queries 512 --ode-batch-size 256 \
  --confirm-bounded-validation-diagnostic
```

Focused verification passed `25/25` tests before inference. No CUDA/NVML,
non-finite, leakage, identity or resource failure occurred in either final
run.
