# R3D-Diff

Official research repository for **R3D-Diff: Reliability-Constrained Residual
Retrieval Diffusion for Probabilistic Time-Series Forecasting**.

R3D-Diff studies a failure mode of residual retrieval: similar historical
windows do not necessarily imply compatible future residuals. The method
therefore treats retrieval as uncertain evidence, applies conservative
reliability-aware shrinkage, and models the remaining uncertainty with
residual diffusion.

> This repository is under active research development. Results, protocols,
> and manuscript text may change until the paper is finalized.

## Repository layout

- `models/`, `layers/`: R3D-Diff components and retained forecasting
  backbones.
- `data_provider/`, `exp/`, `utils/`: shared training and evaluation
  infrastructure.
- `scripts/r3ddiff/`: project experiment entry points.
- `tools/`: training, retrieval-memory, sampling, scoring, and audit tools.
- `r3ddiff_analysis/`: frozen protocols, lightweight metrics, reports, and
  the authoritative research state.
- `paper/icassp2027_r3ddiff/`: paper source and figures.
- `third_party/`: protocol-matched external baseline code kept separate from
  the proposed method.

Large datasets, checkpoints, memory banks, and sample caches are intentionally
excluded from Git.

## Frozen evaluation protocol

The primary setting uses ETTm1, Weather, ECL, and Traffic with input length
336 and prediction length 192. Each probabilistic forecast contains 100 raw
samples. MSE, MAE, sample CRPS, and D3U-style CRPS_SUM are computed from the
same ensemble. Formal comparisons do not use test-time or post-hoc spread
calibration.

For the current authoritative status and next experiment, see:

- [`r3ddiff_analysis/CURRENT_STATE.md`](r3ddiff_analysis/CURRENT_STATE.md)
- [`r3ddiff_analysis/NEXT_TASK.md`](r3ddiff_analysis/NEXT_TASK.md)
- [`r3ddiff_analysis/raw_to_raw_training_and_evaluation_flow_v1.md`](r3ddiff_analysis/raw_to_raw_training_and_evaluation_flow_v1.md)

## Setup

Python 3.11 or newer is required. The repository uses `uv`:

```bash
uv sync
```

CUDA and PyTorch builds must match the local GPU environment. Some retained
backbone models have optional dependencies that are not needed for R3D-Diff.

Before running an artifact-dependent experiment, verify that the current
worktree can see the canonical caches:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py --require-artifacts
```

Run the lightweight test suite with:

```bash
.venv/bin/python -m unittest discover -s tests
```

Experiment commands are protocol-specific. Use the matching entry point in
`scripts/r3ddiff/` together with the frozen protocol recorded in
`r3ddiff_analysis/`; do not infer a final-test configuration from an older
script alone.

## Reproducibility and data safety

- Validation and test queries retrieve from training memory only.
- Training self-retrieval excludes the query itself.
- Retrieval normalization uses training statistics only.
- Model and retrieval configuration selection is validation-only.
- Raw sample ensembles are scored without test-driven tuning.

See [`AGENTS.md`](AGENTS.md) for the full project rules and
[`r3ddiff_analysis/WORKSPACE_POLICY.md`](r3ddiff_analysis/WORKSPACE_POLICY.md)
for artifact handling.

## Acknowledgements and license

The forecasting backbone infrastructure and several retained model
implementations are derived from
[THUML Time-Series-Library](https://github.com/thuml/Time-Series-Library).
External baseline code remains under `third_party/` with its own attribution.

This repository retains the upstream MIT license and copyright notice in
[`LICENSE`](LICENSE). Individual third-party components may carry additional
license or citation requirements.
