# Experiment Protocol

- Datasets: ETTm1 (7 variables), Weather (21), Electricity/ECL (321), Traffic (862).
- Task: multivariate forecasting, `seq_len=336`, `pred_len=192`, `features=M`.
- Seed and ensemble: seed 2021, 100 raw samples per test query.
- Data discipline: train-only normalization and retrieval memory; train/validation only for selection; train queries exclude self neighbors; test is used only after freeze.
- Point prediction: ensemble mean. Metrics: MSE and MAE.
- Marginal probabilistic metric: empirical sample CRPS.
- Aggregate metric: sum variables per horizon, evaluate quantiles 0.05 to 0.95 with pinball loss, normalized by absolute aggregate targets (`CRPS_SUM`).
- Coverage metric: empirical central 90% interval coverage (`PICP90`).
- Reporting: raw-to-raw only; `sum_scale=1.0`, `residual_scale=1.0`; no post-hoc test-time calibration.
- Gate: R3D point MSE and MAE must be no more than 1% worse than the frozen PatchTST backbone.
- External baseline evidence: D3U/NsDiff four full rows; RATD adapter full ETTm1/Weather plus diagnostic ECL q128/Traffic q32; TEDM four full rows with unresolved paper-eligibility metadata.

## Frozen R3D-Diff sampler configuration disclosure

- Common: `top_k=5`, `softmax_temperature=0.15`, 20 deterministic DDIM sampling steps, and 100 raw samples.
- ETTm1: global prior scaling, `rho=1`, `lambda=0.08`.
- Weather: element-adaptive reliability, `(lambda,tau)=(0.5,1.0)`.
- ECL: element-adaptive reliability, `(lambda,tau)=(1.5,1.5)`.
- Traffic: element-adaptive reliability, `(lambda,tau)=(0.5,1.0)`.
- Provenance: ETTm1 formal selection and raw-score record; Weather standard validation/test protocols; ECL frozen evaluation protocol; Traffic standard validation protocol and frozen raw test record.

## Required follow-up experiments (all pending)

No item below is current manuscript evidence. Test access remains frozen until each validation protocol, seed set, and configuration identity is declared.

### P0: cached-sample rescoring

After verifying sample-manifest hashes, rescore the existing raw 100-sample ensembles for R3D-Diff and every baseline with compatible complete caches.

- Joint score: multivariate Energy Score per query and horizon, averaged over the test set. Use the unbiased off-diagonal ensemble estimator and report within-dataset values; do not compare raw magnitudes across different channel counts.
- Dependence-sensitive score: Variogram Score with a fixed exponent and a train-defined channel-pair set. Use every pair for ETTm1; for ECL/Traffic freeze a common set containing train-correlation pairs and seeded uniform pairs before opening test scores.
- Second-moment recovery: compare the average forecast covariance from ensemble deviations with the average realized error outer product. Report relative Frobenius error and correlation-matrix MAE. This is an aggregate diagnostic, not proof of conditional covariance recovery for each query.
- Calibration: empirical coverage at nominal 50/60/70/80/90/95%, mean interval width, WIS, and absolute calibration error. Keep the original raw result primary.
- Optional recalibration: one global spread factor selected on validation only and then frozen for test. Give every compared method the same validation budget and label this row as a supplemental diagnostic, never as a replacement for raw-to-raw results.

### P1: reliability-component ablation

Weather is the primary complete ablation dataset because its frozen main configuration already uses element-adaptive disagreement and concentration. Retrain every condition with the same backbone, retrieval bank, optimization budget, checkpoint rule, `K`, `T`, sampler, and seed 2021.

- Full: disagreement and concentration, element-adaptive.
- Only disagreement: set the concentration multiplier to one.
- Only concentration: set the exponential disagreement factor to one.
- No adaptive reliability: set `rho=1` while retaining the same validation-frozen `lambda`.
- Unshrunk retrieval: set `rho=1` and `lambda=1`.
- Query-adaptive versus element-adaptive disagreement.
- No retrieval: reuse only if its checkpoint and evaluation protocol match the ablation family; otherwise retrain.
- Naive residual addition: deterministic `mu+r_bar`, evaluated separately from diffusion.

ETTm1 needs a bridge experiment between its reported global-scaling configuration and a newly trained element-adaptive configuration. Traffic needs only Full versus no-adaptive reliability plus the existing no-retrieval control, unless the Weather ablation contradicts the mechanism claim.

### P1: repeated-run robustness

- Run three training seeds for Weather Full and the strongest reliability-removal control chosen before viewing test scores. Report mean, standard deviation, and all seed values.
- If resources permit, add two seeds for Traffic Full. If omitted, retain the explicit single-seed limitation; paired resampling cannot be presented as training-seed variance.
- For every dataset, compute a paired moving-block bootstrap confidence interval over ordered test windows for the Full-minus-baseline metric difference. Freeze the block rule before scoring; use at least 2,000 replicates and report the effect and 95% interval rather than relying on a p-value.
- If many ablations receive formal hypothesis tests, predeclare the comparison family and apply Holm correction. Exploratory sensitivity plots should not be called confirmatory tests.

### P2: hyperparameter sensitivity

Use Weather validation only for one-factor-at-a-time sensitivity around the frozen configuration: `K in {3,5,10}`, `T in {0.05,0.15,0.30}`, `tau in {0.5,1.0,2.0}`, and `lambda in {0.25,0.5,1.0}`. Retrain when a value changes the training condition. Freeze the selected sensitivity protocol before any test rescore; do not select a new main configuration from test performance.

### P1: efficiency and memory

On a fixed Traffic hardware/software environment, measure retrieval-bank build time and size, warm-cache retrieval latency, end-to-end latency for 100 samples, peak GPU memory, and peak host RSS. Compare Full with No-Retrieval using identical query batches and sampler steps. Report median and interquartile range after warm-up together with the number of repetitions; separate one-off offline indexing cost from per-query inference cost.

### External methods

Do not begin a broad new baseline sweep before P0/P1 evidence is complete. If one joint-forecasting baseline is added, it must first pass an official-semantics audit and emit the same raw 100-sample shape under the frozen split. Methods that cannot satisfy this contract should be discussed rather than inserted into a numeric table.
