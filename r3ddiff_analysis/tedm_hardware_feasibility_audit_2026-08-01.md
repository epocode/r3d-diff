# TEDM Hardware and Reproduction Feasibility Audit

Date: `2026-08-01`

## Scope

This is a read-only feasibility audit. It inspected the current machine, the
official TEDM repository and the frozen R3D-Diff protocol. It did not clone
TEDM, install dependencies, access validation/test data, or start training or
sampling.

Official sources inspected:

- ICLR 2026 project page: <https://iclr.cc/virtual/2026/poster/10007790>
- official repository: <https://gitlab.com/dlr-dw/tedm>
- official README and configuration/source files on the repository `main`
  branch, accessed on `2026-08-01`

## Machine Snapshot

Captured at `2026-08-01T11:39:33+08:00`:

| Resource | Available hardware | Audit interpretation |
| --- | --- | --- |
| GPU | RTX 5070, `12,227 MiB`; `10,554 MiB` free; compute capability `12.0` | Adequate for bounded TEDM training/sampling, but not for stock 100/300-track batches on high-dimensional data |
| CPU | Intel i5-12400, 6 cores / 12 threads | Adequate; preprocessing and streaming metrics may be CPU-bound |
| RAM | `9.7 GiB`, `8.8 GiB` available | Primary hardware constraint; full probabilistic arrays must never be accumulated in RAM |
| Swap | `8.0 GiB`, `7.9 GiB` free | Emergency margin only, not a substitute for streaming |
| Disk | ext4, `820 GiB` free | Adequate for resumable float32 part caches if temporary duplication is prohibited |
| Current PyTorch | `2.11.0+cu128`, CUDA available | GPU works, but differs materially from TEDM's pinned `torch==2.0.1` |

The host runs under the Microsoft hypervisor. This does not block the work,
but sustained part-file I/O should be benchmarked before a full campaign.

## Sampling Complexity

TEDM is not sampled like a conventional DDPM. The official TEDM sampler makes
one denoiser call per rollout time point. It aligns diffusion time with the
physical time axis, so a horizon-`H` forecast uses `H` rollout calls rather
than an inner 18/50/100-step denoising chain for every forecast point. This is
the paper's stated linear-in-horizon sampling property.

Probabilistic cost is nevertheless proportional to the number of tracks. For
the frozen project protocol, the useful approximation is `O(100 * H)`, not
`O(S * 100 * H)` with a separate diffusion-step count `S`. The official code
repeats the complete input batch by `n_tracks` before rollout; therefore its
stock probabilistic evaluator is not memory-safe for ECL/Traffic. A matched
adapter must chunk both queries and tracks.

The official TEDM noise schedule is diagonal and does not allocate a dense
`channels x channels` covariance. Traffic's 862 channels therefore do not by
themselves create a covariance matrix explosion. Architecture choice still
matters: the repository has no official ECL or Traffic configuration, and an
attention model can have channel-quadratic parameters even though the noise
schedule does not.

## Frozen-Protocol Storage

Raw float32 test ensembles with shape `(B,100,192,C)` have the following
known project-level sizes:

| Dataset | Test queries | Channels | Approximate raw test ensemble |
| --- | ---: | ---: | ---: |
| ETTm1 | 11,329 | 7 | `5.67 GiB` |
| Weather | 10,348 | 21 | `15.54 GiB` |
| ECL | 5,069 | 321 | `116.38 GiB` |
| Traffic | 3,317 | 862 | `204.51 GiB` |

The four test ensembles total about `342.1 GiB`. Retaining a corresponding
raw 100-sample validation audit for every selected checkpoint would add about
`165.8 GiB`, for roughly `507.9 GiB` before checkpoints, logs and filesystem
overhead. The current `820 GiB` free space is sufficient, but only if outputs
are written as durable parts and no second monolithic copy is created.

The official evaluator starts with empty NumPy arrays and repeatedly applies
`np.row_stack` until the full split is resident. That design is incompatible
with this machine's `9.7 GiB` RAM for ECL/Traffic and must not be used for a
matched run. Metrics must be accumulated online from the same raw part stream.

## Reproduction Verdict

| Scope | Verdict | Reason |
| --- | --- | --- |
| Official H=96 ETTm1/Weather reproduction | **GO after compatibility smoke** | Model and sampler are lightweight enough; hardware capacity is sufficient |
| Frozen `336 -> 192`, 100 samples, ETTm1/Weather | **GO with adapter** | Track/query chunking and protocol-separated validation/test are required |
| Frozen `336 -> 192`, 100 samples, ECL | **Conditional GO** | 12 GiB VRAM is likely sufficient at small batches, but official architecture/config is absent and RAM-safe export is mandatory |
| Frozen `336 -> 192`, 100 samples, Traffic | **Conditional GO, benchmark required** | No official config; 862 channels and 100 tracks require query batch 1 plus track chunks until measured otherwise |
| Stock repository command as a formal matched baseline | **NO-GO** | It evaluates test automatically after training, accumulates the split in RAM, and lacks ECL/Traffic configs |

Overall, the machine can reproduce TEDM, including a plausible four-dataset
matched campaign. Hardware is not the present blocker. The highest risks are
software/protocol engineering and unmeasured Traffic throughput, not the
number of diffusion steps.

## Compatibility and Fairness Risks

1. TEDM pins Python 3.10-era packages and `torch==2.0.1`. That wheel predates
   the RTX 5070 compute capability; forcing the exact pin is unlikely to be a
   viable GPU environment. A dedicated environment using a current
   RTX-5070-capable PyTorch must pass equivalence and finite-output smokes.
2. Official results use horizon 96. The frozen project uses context 336 and
   horizon 192, so matched results are a protocol adaptation, not a literal
   reproduction of the published table.
3. The official repository provides ETTm1 and Weather configs but no ECL or
   Traffic configs. Those rows require validation-only architecture and
   hyperparameter selection and must be labeled out-of-paper extensions.
4. Official configs disable validation checking, while `main.py` evaluates
   test immediately after training. The matched runner must select a
   checkpoint without test access, freeze it, audit one raw validation
   ensemble, and only then permit frozen test.
5. The README reports corrected post-publication data handling and says its
   current numbers differ from the paper. Source identity and corrected
   train-only scaling must be pinned; paper averages remain targets rather
   than protocol-matched results.

## Required Preflight Before Any Long Run

The next safe stage is a bounded no-test preflight, not full training:

1. Pin a TEDM source commit and create an isolated environment without
   changing the current project environment.
2. Add a train/validation-only dataset adapter for the frozen split and
   train-only scaler.
3. Add query and track chunking plus resumable float32 part output and online
   MSE/MAE/CRPS/CRPS_SUM accumulation.
4. Run one training-step CUDA smoke on ETTm1 and Traffic, then a fixed
   synthetic or validation-only `H=192`, 100-track benchmark.
5. Measure peak VRAM, RAM, seconds per query and part-file throughput before
   estimating total campaign time or requesting full-test authorization.

No reliable wall-clock estimate should be claimed before this benchmark.
