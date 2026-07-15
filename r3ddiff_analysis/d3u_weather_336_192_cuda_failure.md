# D3U Weather-336-192 CUDA Failure

Date: `2026-07-15`

## Summary

The authorized Weather matched D3U run stopped during diffusion epoch 11 validation because physical GPU 2 disappeared from CUDA and NVML. No CPU fallback, alternate-GPU restart, full-test evaluation, or checkpoint overwrite was attempted.

## Last Valid Boundary

- Condition model early-stopped normally after epoch 7.
- Best condition validation loss: `0.464963` at epoch 4.
- Diffusion epoch 10 completed validation normally and saved the best checkpoint at validation loss `0.033776`.
- Diffusion epoch 11 training completed; its validation failed before a valid epoch-11 selection decision.
- No formal Weather test part was generated.

## Error Evidence

The final traceback reports an invalid diffusion timestep index `1024023209` for a tensor of length 100. At the same time:

- `nvidia-smi` reported `Unable to determine the device handle ... Unknown Error` for physical GPU 2;
- PyTorch CUDA device count changed from 3 to 2;
- the Weather child became defunct under detached wrapper PID `37509`.

This combination is treated as a device failure, not a model/data bug, until the GPU is restored and a clean rerun proves otherwise.

## Preserved Artifacts

- condition checkpoint SHA-256: `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`
- diffusion checkpoint SHA-256: `cf2659fe9babec6c7d0ae71ad1389d4263644c46a4218815d18a95f7bf4c0a75`
- log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`

The diffusion checkpoint is not promoted as a completed formal result because training did not terminate through its validation-only patience rule.

## Unaffected Work

The existing ECL q2048 No-Retrieval job on physical GPU 1 continued writing valid test parts after the Weather failure.
