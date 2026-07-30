# Next Task: Resume RATD ETTm1 Proxy-Loss Train/Validation

## Objective

After the SimDiff matched point baseline completion, resume the formal RATD
ETTm1 no-test train/validation stage using the optimized matched runner and
the unified validation information-budget rule.

## Frozen Launch Plan

- Dataset/protocol: ETTm1, `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, seed `2021`.
- Devices: `cuda:0,1,2,3` on the four RTX 2080 Ti GPUs.
- Training: `epochs=50`, `batch_size=32`, `val_batch_size=32`, `--amp`,
  `sample_chunk_size=25`, `patience=10`, `validation_interval=1`.
- Checkpoint selection: `--checkpoint-selection proxy_loss`, meaning
  validation-only RATD diffusion/proxy loss selects the checkpoint.
- Raw validation audit: after the checkpoint is selected, run one raw
  100-sample validation ensemble audit on that selected checkpoint and record
  MSE, MAE, sample CRPS, CRPS_SUM, and PICP from the same raw ensemble.
- Forbidden before validation freeze: test dataset/loader/test scoring,
  frozen-test sampling, post-hoc calibration, large artifact relocation, and
  `paper/` work.
- Monitoring: launch through a run directory with stdout/stderr logs,
  `train_val_status.json`, `validation_freeze.json`, and QQ completion monitor
  registration bound to the actual long-running PID.

## Completion Boundary

The stage is complete only when RATD ETTm1 validation freeze exists or the run
fails closed with a documented CUDA/resource/protocol error. Frozen test remains
forbidden until the user later grants separate test access.
