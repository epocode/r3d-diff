# RATD Adapter Reproduction Protocol - 2026-07-30

## Label

This run is **RATD adapter reproduction**, not faithful official RATD.

Reason: the public/local official RATD reference path is incomplete, and the
available official TCN checkpoint/config are tied to `L=96,H=168`. The
R3D-Diff frozen protocol requires `seq_len=336,pred_len=192`. No public
official `336/192` reference artifacts were found.

## Frozen Local Protocol

- dataset: `ETTm1` first;
- `seq_len=336`;
- `pred_len=192`;
- `features=M`;
- `samples=100`;
- `seed=2021`;
- train/validation only before freeze;
- test split, test loader, frozen-test sampling, and post-hoc calibration are
  forbidden until separate user authorization.

## Adapter Reference Conditioning

The adapter uses the closest local replacement for RATD's missing TCN
reference generator:

- reference mode: `nearest_train_history`;
- similarity: cosine similarity over train-standardized history windows;
- train queries retrieve from train memory with self-retrieval excluded;
- validation queries retrieve train memory only;
- top-3 retrieved future windows are concatenated into RATD's `(3*H,C)`
  reference tensor;
- reference cache is precomputed under each run directory and includes
  manifest hashes for train and validation reference indices.

This is not an official TCN encoder. It is a transparent adapter designed to
preserve RATD's reference-conditioned inference semantics as much as possible
under the matched protocol.

## Training And Selection

- four GPUs: `cuda:0,1,2,3`;
- batch size: `32`;
- validation batch size: `32`;
- epochs: `50`;
- patience: `10`;
- checkpoint selector: validation-only proxy diffusion loss with
  `model(batch,is_train=0)`;
- after selection, run one raw 100-sample validation ensemble audit from the
  selected checkpoint;
- MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP are computed from the
  same raw ensemble;
- AMP is disabled because prior `nearest_train_history --amp` smoke produced
  NaN raw-audit metrics.

## Stop Conditions

Fail closed on:

- CUDA unavailable or NVML/device mismatch;
- any test split/loader/test scoring before validation freeze;
- non-finite train loss, validation proxy loss, or raw validation metrics;
- identity mismatch in data SHA, train-only scaler hash, RATD source hash, or
  reference-cache manifest;
- exceeding the confirmed local run budget;
- QQ monitor registration failure.

## Reporting Boundary

The resulting checkpoint can be used to decide whether the adapter is worth a
separate frozen-test request. It must not be reported as official RATD unless
later validated against official `336/192` artifacts.
