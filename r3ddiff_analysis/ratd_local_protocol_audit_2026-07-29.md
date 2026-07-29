# RATD Matched Baseline Local Protocol Audit

Date: `2026-07-29`

Scope: local protocol and executability audit only. No training, test access,
frozen-test sampling, post-hoc calibration, downloads, extra dataset access, or
`paper/` work was performed.

## Verdict

Protocol preparation is **GO**. Full RATD training is **NO-GO** until a matched
wrapper and no-test smoke pass. Frozen test is **NO-GO** until a validation
freeze exists and the user separately authorizes test access.

The best first dataset is **ETTm1**. It has the lowest channel count, lowest
full-test raw tensor size, and complete local R3D/D3U/NsDiff context, making it
the safest way to validate RATD shape conversion and phase control before
moving to Weather, ECL, or Traffic.

## RATD Repository State

- Path: `/root/coding/RATD`
- Git status: `main...origin/main`, modified `exe_forecasting.py`
- HEAD: `719e400` (`Update diff_models.py`)
- Recent commits: `719e400`, `e6c342d`, `a22685f`, `dedfa2f`, `43d1a3e`
- Local modification: `exe_forecasting.py` changes the default device from
  `cuda:5` to `cuda:0`

Key source hashes:

| File | SHA256 |
| --- | --- |
| `exe_forecasting.py` | `c3717d1ee43ddf0f273588e9f89a875f74d1077f2b283c4d479374dd23514c0f` |
| `dataset_forecasting.py` | `d8d55284728cc917044232cbbfe38a9ee5036dba8931ed25e78674131c388240` |
| `main_model.py` | `0cb81f6b721ead7d1eb3e23ef1ab3ddcdb412b52c8b874e79468d89951ceda26` |
| `utils.py` | `0c388ae62f4533835c749802ee4284580f17771479235893b6dd08bd7cc964b4` |
| `diff_models.py` | `92fc8b80e1d228f998b9559c1762c7a1dc8c53dcb333ca640c47ee6853eaf90b` |

## Stock RATD Audit

The local RATD code is an electricity-only prototype, not a matched runner.
README exposes `python exe_forecasting.py --datatype electricity`; the stock
forecasting dataset hardcodes `seq_len=96`, `pred_len=168`, `target_dim=321`,
and the path `/data/0shared/liujingwei/dataset/ts2vec`.

Major protocol risks:

- `exe_forecasting.py` loads config/checkpoints from hardcoded
  `/data/0shared/liujingwei/...` paths.
- `get_dataloader()` always constructs train, validation, and test datasets.
- `exe_forecasting.py` calls `evaluate()` after training, so stock execution
  touches test immediately.
- `utils.train()` has validation-loss selection commented out and saves
  `model.pth` periodically/finally rather than selecting by validation CRPS.
- `dataset_forecasting.py` expects missing `./dataset/TCN/ele_idx_list.pt`.
- `RATD_Forecasting.process_data()` returns 7 values while
  `RATD_Forecasting.evaluate()` unpacks 6, so the current evaluate path is
  likely broken.
- RATD local `data/ts2vec/electricity.csv` SHA256
  `3ad8e440fe058de0b58eb28dde395dfe68cc81022e234a26cb65ddc9723ad207`
  does not match R3D ECL.

Sample conversion is still plausible: `impute()` returns `(B,S,C,L)` and
`utils.evaluate()` permutes to `(B,S,L,C)`. A matched wrapper can take the last
`pred_len=192` positions to export `(B,S,H,C)` and targets `(B,H,C)`, but this
must be proven by a smoke before any long run.

## Repro Pack Audit

`r3ddiff_analysis/ratd_external_repro_pack_2026-07-28/` is usable as design
input. It contains the data manifest, adapter guide, Codex prompt, return
template, scoring tools, and NsDiff examples. The NsDiff runner/examples should
be reused only for phase control, artifact schema, hash recording, raw sample
shape checks, and same-ensemble scoring. They must not be copied as RATD model,
loss, diffusion, retrieval, or conditioning logic.

## Dataset Audit

Hash method: CSV SHA256 over file bytes; scaler mean/std SHA256 over
`np.ascontiguousarray(StandardScaler.fit(train_slice).mean_/scale_, dtype=float64).tobytes()`.
Split ranges are half-open `[start,end)`.

| Dataset | Path | SHA256 | Rows | C | Train / Val / Test Windows | Raw Test Samples GiB |
| --- | --- | --- | ---: | ---: | --- | ---: |
| ETTm1 | `/root/coding/dataset/ETT-small/ETTm1.csv` | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` | 69680 | 7 | 34033 / 11329 / 11329 | 5.67 |
| Weather | `/root/coding/dataset/weather/weather.csv` | `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` | 52696 | 21 | 36360 / 5079 / 10348 | 15.54 |
| ECL | `/root/coding/dataset/electricity/electricity.csv` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | 26304 | 321 | 17885 / 2441 / 5069 | 116.38 |
| Traffic | `/root/coding/dataset/traffic/traffic.csv` | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` | 17544 | 862 | 11753 / 1565 / 3317 | 204.51 |

Train-only scaler hashes:

| Dataset | Mean SHA256 | Std SHA256 |
| --- | --- | --- |
| ETTm1 | `efbb44e7d11445f1b25737c4fa7b4045edfd64e3b43a36eb4cf628f64470784c` | `8509f7eee3d52da66b07e2bf06e245577d9335f7e04d2cd0efe321a9a663efa0` |
| Weather | `7796a7bad42925747c2c2fe7d6d7fb92f820da719c5655d41b8e44f3804b9160` | `0c07fbdc2b0d1cd44e4139a70afc46484ffdab7b7a2a30447631c0cab7a7494f` |
| ECL | `121a80881f03ec6b204298bf392658d21a5b0ab3cfa75a47f752d6206dfd0e38` | `dbfac006310f5f1775f137de1e03dee43db080249f6aac6fca8baec00e440ca0` |
| Traffic | `3145d51d6a77cdf7b725424d7dcd51ee8e135795563951eb903eed8a14090b47` | `99c48fc8bcf36467bef05bcf176c6e37c2fc22c84b6aa209403eea49750bce8e` |

## Matched Runner Design

Recommended implementation: add
`tools/run_ratd_matched_336_192.py` in the R3D repository and import RATD via
`PYTHONPATH=/root/coding/RATD`. Keep stock RATD source unchanged unless a tiny
patch is unavoidable and separately audited.

The runner should provide:

- `preflight`: source/data hash checks, static stock test-access audit, split
  and scaler manifest.
- `loader-smoke`: train/validation loaders only, no test construction.
- `synthetic-export-smoke` or tiny real validation smoke: prove
  `(B,100,192,C)` samples, `(B,192,C)` targets, and scorer compatibility.
- `train-val`: validation-only checkpoint selection by raw validation sample
  CRPS and `validation_freeze.json`.
- `frozen-test`: gated on validation freeze and explicit user confirmation.
- part cache: `part_XXXXX.npz` with samples, targets, split-local query range,
  dtype, shape, and hashes.
- standardized rescore: same raw ensemble computes MSE, MAE, sample CRPS,
  D3U-style CRPS_SUM, and PICP90.

The wrapper must not call stock `get_dataloader()`, `exe_forecasting.py`, or
`utils.evaluate()` for Phase 1 because those paths construct or consume test.

## Phase Boundaries

No-test train/validation:

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed `2021`.
- Train/validation only; test dataset, test loader, and test scoring forbidden.
- Checkpoint selected by validation-only raw sample CRPS.
- Long run requires user confirmation of total time, GPU, disk, recovery,
  stop conditions, and QQ monitor registration.

Frozen test:

- Requires completed `validation_freeze.json`.
- Requires separate user confirmation for test access.
- Uses exactly the frozen checkpoint/config.
- Scores the raw 100-sample ensemble directly; no post-hoc calibration.
- MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90 must come from one
  raw ensemble.

Future long runs must register the QQ monitor with actual PID/start ticks,
command fragment, run directory, status file, and completion marker. The
default progress command shown to the user should print only epoch/batch or
part/query/sample coverage unless debugging is requested.

