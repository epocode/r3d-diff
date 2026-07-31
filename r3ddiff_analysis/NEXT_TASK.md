# Next Task: Run RAFT Matched Four-Dataset Continuous Reproduction

## Objective

After explicit confirmation of the frozen resource and test-access envelope,
run the deterministic RAFT point baseline sequentially on ETTm1, Weather, ECL,
and Traffic using the guarded matched runner.

## Frozen Launch Plan

- Protocol: all four datasets, `seq_len=336`, `pred_len=192`, `features=M`,
  seed `2021`, MSE/MAE only.
- Hardware: exclusive `cuda:0` on the single RTX 5070; CPU fallback forbidden.
- Model: official clean RAFT commit
  `bfe2320f5d719d1e2a024330de3410b370bbb2a9`, periods `{1,2,4}`,
  temperature `0.1`, batch `32`, 10 epochs, official type-1 LR schedule.
- Frozen paper horizon-192 settings: LR `1e-3` for all datasets; top-m
  `20/1/1/1` for ETTm1/Weather/ECL/Traffic.
- Selector: minimum full-validation MSE; test remains uninstantiated until
  `validation_freeze.json` exists for that dataset.
- Frozen test: stream full-coverage MSE/MAE from the selected checkpoint;
  write no prediction arrays and no probability metrics.
- Budget: at most 12 total hours and 5 GiB new outputs; exact retrieval caches
  resume by candidate block and training resumes by completed epoch.
- Monitoring: bind each actual long-running PID, PID start ticks, command,
  run directory, status file, and completion marker to the QQ monitor.

## Completion Boundary

The stage is complete only when all four validation freezes and full-coverage
`test_metrics.json` files are verified, or the continuous run fails closed with
a documented CUDA/resource/protocol error. Execution remains forbidden until
the user confirms the full envelope above, including post-freeze test access.
