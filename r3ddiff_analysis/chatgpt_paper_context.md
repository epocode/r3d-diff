# ChatGPT Paper Context for R3D-Diff

Updated: `2026-07-27`

This file is a compact, curated context for asking ChatGPT or other code-aware
assistants to review the paper writing through the GitHub repository. It is not
a raw experiment log. Prefer this file, `CURRENT_STATE.md`, `main_table_336_192.md`,
and `comparison_units_192_audit.md` over the full historical `experiment_log.md`
when giving writing advice.

## One-Sentence Claim

R3D-Diff studies how to use historical residual retrieval safely inside
residual diffusion for probabilistic time-series forecasting: retrieved
historical residuals are treated as unreliable evidence, not as deterministic
corrections or strong denoising references.

## Intended Contribution

The paper should not claim that it invents residual diffusion or retrieval
guidance. Its contribution is narrower and safer:

1. Identify the reliability risk of residual retrieval: similar histories do
   not necessarily imply similar future residuals.
2. Introduce reliability-constrained residual retrieval for residual diffusion.
3. Treat retrieved residuals as uncertain evidence, with conservative shrinkage
   and uncertainty conditioning.
4. Show that this design preserves point forecasting accuracy and improves
   aggregate probabilistic forecasting, especially CRPS_SUM.

## Relation to Existing Work

| Prior line | What it already contributes | What R3D-Diff should not claim | R3D-Diff's position |
| --- | --- | --- | --- |
| PatchTST-style backbones | Strong deterministic point forecasts | A new point forecasting backbone | Uses a strong backbone and preserves its point accuracy |
| D3U | Residual diffusion / residual uncertainty after a backbone forecast | Residual decomposition or residual diffusion as the core novelty | Adds reliability-aware historical residual retrieval inside residual diffusion |
| RATD | Retrieval-augmented diffusion / historical references for diffusion | First retrieval-guided diffusion forecasting method | Studies when retrieved residual references are unreliable and limits their influence |
| NsDiff | Non-stationary uncertainty modeling in diffusion forecasting | Non-stationary diffusion as the novelty | Used as an external probabilistic baseline |

Safe framing:

> D3U tells us to model residual uncertainty; RATD tells us retrieval can guide
> diffusion; R3D-Diff asks when retrieval should not be trusted, and makes
> historical residual retrieval safer through reliability-constrained
> conditioning.

## Plain-Language Story

Real forecasting systems often need more than one predicted future. They need a
distribution of plausible futures, because downstream decisions depend on
uncertainty. Diffusion models are attractive because they can sample multiple
future trajectories, but their quality depends on reliable conditioning.

Historical memory is a natural source of extra information. If the current
history looks like some past windows in the training set, their future residuals
may help predict the current uncertainty. However, this analogy is fragile in
time series. Two windows can look similar before the prediction boundary but
diverge afterwards because of regime changes, phase mismatch, shocks, or hidden
factors.

R3D-Diff is built around this risk. It uses historical residuals, but does not
trust them blindly. Retrieved residuals become uncertain evidence. When the
retrieval looks reliable, it can guide the residual diffusion model; when it is
unreliable, its influence is shrunk so that the model is not forced to copy a
misleading historical future.

In short, the paper is about teaching a probabilistic forecaster to "look up
similar past cases, but stay skeptical."

## Main Current Results

Protocol: `seq_len=336`, `pred_len=192`, multivariate features, 100 raw samples,
raw-to-raw scoring, no post-hoc spread calibration. Lower is better except
PICP90, whose nominal target is 0.9. `--` means no current matched raw result.

| Dataset | Model | MSE | MAE | CRPS | CRPS_SUM | PICP90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | PatchTST | 0.330884 | 0.368625 | -- | -- | -- |
|  | NR diffusion | 0.330878 | 0.368405 | 0.301584 | 0.602948 | 0.542 |
|  | D3U | 0.334384 | 0.371021 | **0.278857** | 0.572685 | 0.822 |
|  | NsDiff | 0.430363 | 0.427795 | 0.323697 | 0.629418 | 0.806 |
|  | **R3D-Diff** | **0.330447** | **0.367873** | 0.292550 | **0.544465** | **0.876** |
| Weather | PatchTST | 0.195374 | 0.241837 | -- | -- | -- |
|  | NR diffusion | 0.195374 | 0.241837 | 0.203363 | 0.289229 | 0.478 |
|  | D3U | 0.199376 | 0.248823 | **0.194928** | 0.283381 | 0.781 |
|  | NsDiff | 0.231706 | 0.287728 | 0.236023 | 0.301209 | 0.847 |
|  | **R3D-Diff** | **0.193734** | **0.241535** | 0.203012 | **0.272356** | 0.768 |
| ECL | PatchTST | 0.153500 | 0.247189 | -- | -- | -- |
|  | D3U | 0.150567 | 0.246314 | **0.188479** | 0.142378 | 0.950 |
|  | NsDiff | -- | -- | -- | -- | -- |
|  | **R3D-Diff** | **0.147321** | **0.241160** | 0.279625 | **0.138549** | **0.980** |
| Traffic | PatchTST | 0.408752 | 0.276138 | -- | -- | -- |
|  | NR diffusion | 0.408752 | 0.276138 | 0.279767 | 0.160701 | 0.946 |
|  | D3U | **0.404903** | 0.277472 | **0.212359** | 0.171845 | 0.925 |
|  | NsDiff | -- | -- | -- | -- | -- |
|  | **R3D-Diff** | 0.405703 | **0.272876** | 0.331733 | **0.155666** | **0.963** |

## Current Evidence Summary

- Against D3U, R3D-Diff wins CRPS_SUM on all four datasets, but loses marginal
  CRPS on all four datasets.
- Against NsDiff, current matched results exist for ETTm1 and Weather; R3D-Diff
  wins both CRPS and CRPS_SUM on both completed datasets.
- Against no-retrieval residual diffusion, R3D-Diff wins most available
  probability units, supporting the value of historical residual evidence when
  used conservatively.
- Point forecasting is preserved: all four Full R3D rows pass the 1% point
  non-regression gate relative to the backbone.

## What the Paper Can Claim

Reasonable claims:

- Historical residual retrieval is useful for probabilistic forecasting when
  its reliability is controlled.
- R3D-Diff preserves point forecasting accuracy while improving aggregate
  uncertainty modeling.
- The strongest current evidence is the consistent CRPS_SUM improvement against
  D3U across ETTm1, Weather, ECL, and Traffic.
- Matched NsDiff evidence on ETTm1 and Weather is favorable to R3D-Diff.

Claims to avoid:

- Do not claim residual diffusion itself as novel.
- Do not claim retrieval-guided diffusion itself as novel.
- Do not claim R3D-Diff universally outperforms D3U.
- Do not claim marginal calibration is solved; marginal CRPS against D3U is
  currently weak.
- Do not mix historical calibrated results with current raw-to-raw formal
  results.
- Do not present paper-average or protocol-mismatched baselines as matched
  results.

## Missing Baseline Coverage

Probability main table target baselines:

| Baseline | Current status |
| --- | --- |
| D3U | Complete on ETTm1, Weather, ECL, Traffic |
| NsDiff | Complete on ETTm1 and Weather; ECL train/validation is running/prepared; Traffic not started |
| RATD | No current four-dataset matched raw results |
| TEDM | Selected as a planned probabilistic baseline, but no current matched raw results |

Internal controls:

| Control | Current status |
| --- | --- |
| PatchTST backbone | Available for point non-regression |
| NR diffusion | Available on ETTm1, Weather, Traffic; ECL has internal/fixed-query evidence but not the same final matched coverage |
| Naive Retrieval | Planned internal control, not yet complete in the current final table |

Point-only supplementary baselines:

| Baseline | Current status |
| --- | --- |
| RAFT | Planned point-only baseline |
| SimDiff | Planned point-only baseline |
| SARAF | Planned point-only baseline |

These point-only baselines should not enter CRPS or CRPS_SUM denominators unless
their raw probabilistic sample semantics are separately verified under the
frozen protocol.

## Suggested Writing Angle

The paper should be written as a reliability story, not as a module-stacking
story.

Recommended introduction arc:

1. Probabilistic forecasting needs diverse futures while preserving point
   accuracy.
2. Residual diffusion is a strong foundation because it models uncertainty
   around a backbone forecast.
3. Retrieval can add case-level historical residual evidence, but time-series
   similarity is unreliable.
4. Naively trusting retrieved futures can mislead diffusion.
5. R3D-Diff makes residual retrieval conservative and reliability-aware.
6. Results show preserved point accuracy and strong aggregate uncertainty gains,
   while marginal calibration remains the main limitation.

Short pitch:

> R3D-Diff does not simply add retrieval to diffusion. It asks when retrieval
> should be trusted, and uses retrieved historical residuals only as
> reliability-controlled evidence for residual diffusion.

