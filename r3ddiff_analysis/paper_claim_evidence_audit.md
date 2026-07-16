# R3D-Diff Paper Claim–Evidence Audit

Date: `2026-07-16`

## 1. Scope and audit rules

This is a lightweight, Git-only paper audit for the frozen `seq_len=336`, `pred_len=192` line (`AGENTS.md`). It uses only tracked reports and small tracked metrics available at commit `eb1767e`. It does not inspect ignored sample arrays, memory banks, checkpoints, part caches, experiment logs, or the running D3U Traffic artifacts.

Evidence labels used below:

- **paper-level**: complete local full-test result under the frozen 336/192, 100-sample protocol;
- **matched local**: locally executed baseline with the relevant 336/192 protocol; this label alone does not make a comparison formal unless the R3D side is also paper-level;
- **fixed-query**: q512/q2048 subset evidence observed during development, never main-table evidence;
- **diagnostic**: OOF audit, tiny-query, low-sample, smoke, or other mechanism/boundary evidence;
- **pilot**: a deliberately reduced execution used to establish feasibility, not a final number;
- **published target**: a paper-reported average or protocol-mismatched reference, not a local matched result;
- **missing**: no tracked, eligible evidence.

The primary probability metric is sample CRPS. CRPS_SUM is the frozen D3U-style 19-quantile channel-sum score. Lower is better. A formal unit is `(dataset, 192, metric in {CRPS, CRPS_SUM}, baseline)` and requires paper-level R3D plus a protocol-matched baseline. These definitions come from `AGENTS.md`; published targets, fixed-query comparisons, diagnostics, and unavailable baselines do not enter the formal denominator.

## 2. Core paper thesis: what the evidence permits

1. **Historical similarity does not guarantee residual consistency.** The ETTm1 OOF audit shows split-instability: history-similarity/residual-consistency Spearman is `0.433117` on validation but `-0.125386` on test (`residual_bank_risk_ettm1_336_192_oof_compare.md`). This directly supports an ETTm1-scoped risk statement, not a universal theorem across datasets.
2. **Naive residual retrieval can be harmful.** On the same ETTm1 OOF audit, test MSE rises from the zero-residual/base value `0.326715` to `0.622349` with naive retrieval (`residual_bank_risk_ettm1_336_192_oof_compare.md`). This is strong diagnostic evidence of possibility, but only one dataset has an OOF audit.
3. **Retrieval must be used conservatively.** A small ETTm1 prior sweep changes test MSE from `0.299711` to `0.299044` at `shrink=0.02` (`internal_evidence_ettm1_336_192.md`), while unshrunk naive retrieval is severely harmful. The evidence supports conservative shrink as a safety-motivated design choice; it does not prove that the current shrink rule is uniquely necessary or optimal.
4. **Residual diffusion represents uncertainty left after the point backbone, while retrieval contributes additional probabilistic information.** The strongest causal comparison is Full R3D versus No-Retrieval residual diffusion: on ETTm1 full test, Full R3D improves sample CRPS from `0.304906` to `0.286003` and CRPS_SUM from `0.571872` to `0.542630`, with nearly unchanged point metrics (`ettm1_full_r3d_vs_mmpd_result.md`). Weather and ECL reproduce this direction only on fixed-query subsets. The available evidence does not isolate a paper-level deterministic-backbone-versus-diffusion probability unit because PatchTST has no CRPS/CRPS_SUM samples.
5. **The learned reliability gate is not a main contribution.** Its ETTm1 residual Spearman is `-0.1974` on validation and `0.0022` on test (`baseline_targets.md`), while the OOF evidence also shows split instability. It belongs in an ablation/negative-result discussion or limitations, unless stable cross-split and cross-dataset evidence is later obtained.

The defensible high-level contribution is therefore narrower than “retrieval always improves forecasting”: R3D-Diff identifies residual-retrieval risk and combines conservative retrieval conditioning with residual diffusion; current paper-level evidence establishes the mechanism against No-Retrieval on ETTm1, while broad external superiority remains unestablished.

## 3. Claim–Evidence Matrix

| Claim | Dataset / H | Evidence source | Class | Support | Permitted paper location | Current gap |
| --- | --- | --- | --- | --- | --- | --- |
| Historical similarity does not guarantee future-residual consistency | ETTm1 / 192 | `residual_bank_risk_ettm1_336_192_oof_compare.md` | diagnostic, OOF | strong on ETTm1; no cross-dataset replication | qualified abstract motivation;正文; limitations | repeat leakage-safe OOF audit on Weather, ECL, Traffic |
| Naive residual retrieval can harm prediction | ETTm1 / 192 | `residual_bank_risk_ettm1_336_192_oof_compare.md`; `internal_evidence_ettm1_336_192.md` | diagnostic, OOF | strong on ETTm1 | qualified abstract motivation;正文; ablation | no paper-level/cross-dataset naive-retrieval row |
| Conservative shrink is needed to control retrieval risk | ETTm1 / 192 | `internal_evidence_ettm1_336_192.md` | diagnostic prior sweep | moderate, indirect: tiny stable gain plus severe naive harm | method rationale; ablation; limitations | no broad shrink sweep, confidence interval, or cross-dataset full-test evidence |
| Residual diffusion models remaining uncertainty | ETTm1 / 192; Weather/ECL / 192 | `ettm1_full_r3d_vs_mmpd_result.md`; `internal_ablation_table_336_192.md` | ETTm1 paper-level; Weather/ECL fixed-query | moderate; diffusion produces usable distributions, but deterministic PatchTST has no formal probability row | method contribution;正文; ablation | needs a calibrated diffusion-vs-nondiffusion probabilistic ablation if claiming incremental benefit of diffusion itself |
| Conservative retrieval adds value beyond residual diffusion alone | ETTm1 / 192 | `ettm1_full_r3d_vs_mmpd_result.md` | paper-level, matched internal | strong: wins both probability metrics and preserves point metrics | abstract (qualified);正文; ablation; results | only one paper-level dataset |
| Same retrieval contribution generalizes directionally | Weather, ECL / 192 | `internal_evidence_weather_336_192.md`; `ecl_192_q2048_no_retrieval_result.md` | fixed-query q2048 | moderate, consistent but development-observed |正文 exploratory analysis; ablation; limitations | paper-level full-test R3D rows missing |
| Channel-common calibration is dataset-dependent | Weather, ECL / 192 | `internal_evidence_weather_336_192.md`; `internal_evidence_ecl_336_192.md`; `cross_dataset_common_scale_evidence.md` | fixed-query / diagnostic | moderate |正文; ablation; limitations | needs predeclared, full-test validation-only confirmation |
| Full R3D preserves point accuracy within the 1% gate | ETTm1 / 192 | `ettm1_full_r3d_vs_mmpd_result.md` | paper-level | strong against its own backbone/No-Retrieval; not against MMPD |正文; main result footnote | paper-level Weather/ECL/Traffic absent; R3D loses point metrics to MMPD on ETTm1 |
| Full R3D is competitive with external diffusion baselines | ETTm1 / 192 | `d3u_ettm1_336_192_result.md`; `ettm1_full_r3d_vs_mmpd_result.md` | paper-level, matched local | mixed: 2 wins and 2 losses across D3U/MMPD probability units | results; limitations | no clean external-baseline win; other datasets lack paper-level R3D |
| Learned reliability gating is effective | ETTm1 / 192 | `baseline_targets.md`; `internal_evidence_ettm1_336_192.md` | diagnostic negative result | unsupported | ablation negative result; limitations only | stable cross-split and cross-dataset non-oracle signal missing |
| Oracle Retrieval / Oracle Reliability shows deployable performance | ETTm1 / 192 | `internal_evidence_ettm1_336_192.md` | diagnostic oracle analysis | not a deployable claim | analysis only | oracle information is unavailable at inference |

## 4. 336/192 main-result coverage matrix

Each cell gives the best evidence status currently verifiable from tracked files. `ML` means matched local, `PL` paper-level, `FQ` fixed-query, `D` diagnostic, `PT` published target, and `—` missing. A target plus a fixed-query R3D row is still non-formal.

| Dataset | R3D anchor | PatchTST | Naive Retrieval | No-Retrieval residual diffusion | D3U | RATD | MMPD | SimDiff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTm1 | PL full test | ML/PL point backbone | D (OOF; harmful) | ML/PL full test | ML/PL full test | — | ML/PL full test; PT also exists | — |
| Weather | FQ q2048 | ML/FQ point backbone | — | ML/FQ q2048 | ML/PL baseline; comparison non-formal | PT, protocol mismatch | PT paper-average | — |
| ECL | FQ q2048 | ML/FQ point backbone | — | ML/FQ q2048 | ML/PL baseline; comparison non-formal | PT, protocol mismatch | PT paper-average | — |
| Traffic | D q64/s4 | ML/D point backbone | — | — | — in current Git; long run owned elsewhere | — | PT paper-average | — |

Interpretation by baseline:

- **PatchTST** is the deterministic point backbone. It provides MSE/MAE and the 1% non-regression gate, but no CRPS/CRPS_SUM comparison unit by itself.
- **Naive Retrieval** has only ETTm1 diagnostic evidence. It cannot enter a paper-level baseline table yet.
- **No-Retrieval** is paper-level only on ETTm1; Weather and ECL are fixed-query; Traffic is missing.
- **D3U** is a complete matched local baseline on ETTm1, Weather, and ECL. Only ETTm1 can currently form formal units because only ETTm1 has paper-level R3D. The running Traffic job is intentionally not inspected or counted.
- **RATD** values for Weather/ECL are averages over horizons with history length 168, hence published targets with protocol mismatch. There are no eligible 336/192 local units.
- **MMPD** is matched local and paper-level on ETTm1. Weather/ECL/Traffic values are paper averages only.
- **SimDiff** has no registered matched machine-readable 336/192 values for any primary dataset.

## 5. Verifiable numerical summary

### 5.1 Paper-level ETTm1 full test

All rows use 11,329 test windows and 100 samples. The primary CRPS column is sample CRPS.

| Model | MSE | MAE | CRPS | CRPS_SUM | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Full R3D | 0.330447 | 0.367873 | 0.286003 | 0.542630 | `ettm1_full_r3d_vs_mmpd_result.md` |
| No-Retrieval residual diffusion | 0.330878 | 0.368405 | 0.304906 | 0.571872 | `ettm1_full_r3d_vs_mmpd_result.md` |
| D3U-local | 0.334384 | 0.371021 | 0.278857 | 0.572685 | `d3u_ettm1_336_192_result.md` |
| MMPD-local | 0.312078 | 0.354997 | 0.257839 | 0.546865 | `ettm1_full_r3d_vs_mmpd_result.md` |

Full R3D beats No-Retrieval on both probability metrics, loses CRPS but wins CRPS_SUM against each of D3U and MMPD, and does not beat MMPD on point metrics. MMPD's native/sample CRPS is used here; its D3U quantile CRPS (`0.340721`) is an additional metric and must not be substituted silently for sample CRPS.

### 5.2 Matched local D3U baselines

| Dataset | Test rows | MSE | MAE | Sample CRPS | CRPS_SUM | Evidence | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| ETTm1 | 11,329 | 0.334384 | 0.371021 | 0.278857 | 0.572685 | ML/PL | `d3u_ettm1_336_192_result.md` |
| Weather | 10,348 | 0.199376 | 0.248823 | 0.194928 | 0.283381 | ML/PL baseline | `d3u_weather_336_192_result.md` |
| ECL | 5,069 | 0.150567 | 0.246314 | 0.188479 | 0.142378 | ML/PL baseline | `d3u_ecl_336_192_result.md` |
| Traffic | unknown | unknown | unknown | unknown | unknown | missing in current Git | not counted; owned by the parallel task |

Weather and ECL D3U rows are paper-level baseline rows, but their comparisons to q2048 R3D are directional only because the query sets differ.

### 5.3 Fixed-query R3D versus No-Retrieval

| Dataset | Budget | Model | MSE | MAE | CRPS | CRPS_SUM | Source |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| ETTm1 | q2048 | Full R3D | 0.327556 | 0.366042 | 0.284419 | 0.536068 | `internal_evidence_ettm1_336_192.md` |
| ETTm1 | q2048 | No-Retrieval | 0.327849 | 0.366589 | 0.303180 | 0.564357 | `internal_evidence_ettm1_336_192.md` |
| Weather | q2048 | Full R3D repaired | 0.197057 | 0.243054 | 0.210962 | 0.268209 | `internal_evidence_weather_336_192.md` |
| Weather | q2048 | No-Retrieval | 0.198460 | 0.249421 | 0.220241 | 0.291723 | `internal_evidence_weather_336_192.md` |
| ECL | q2048 | Full R3D, CRPS-selected | 0.148496 | 0.241843 | 0.186631 | 0.123979 | `ecl_192_q2048_full_r3d_result.md` |
| ECL | q2048 | No-Retrieval, CRPS-selected | 0.154658 | 0.248241 | 0.192022 | 0.127680 | `ecl_192_q2048_no_retrieval_result.md` |

These rows support an ablation trend only. q512 and q2048 have been observed during development and must never be promoted to untouched paper-level test results.

### 5.4 Metric-specific calibration

ECL q2048 is the clearest explicit example of why selection metrics must be shown separately:

| Model | Validation selection | sum scale | residual scale | Test CRPS | Test CRPS_SUM | Source |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Full R3D | CRPS | 3.0 | 0.25 | 0.186631 | 0.123979 | `ecl_192_q2048_no_retrieval_result.md` |
| Full R3D | CRPS_SUM | 3.0 | 0.25 | 0.186631 | 0.123979 | same source |
| No-Retrieval | CRPS | 3.0 | 0.5 | 0.192022 | 0.127680 | same source |
| No-Retrieval | CRPS_SUM | 2.5 | 0.25 | 0.201901 | 0.129007 | same source |

Full R3D happens to select the same configuration for both metrics; No-Retrieval does not. This coincidence for one model cannot be generalized into a claim that one calibration optimizes both metrics.

Weather q512 also separates the objectives: the CRPS-selected repair uses `sum_scale=0.0` and yields CRPS `0.211653`, CRPS_SUM `0.356545`; the CRPS_SUM-selected repair uses `sum_scale=0.5` and yields CRPS `0.214441`, CRPS_SUM `0.281812` (`internal_evidence_weather_336_192.md`). The q2048 Weather row uses the preselected `sum_scale=0.5` repair and remains fixed-query evidence.

### 5.5 Diagnostic retrieval-risk values

| Bank / split | Base MSE | Naive MSE | Similarity-prior MSE | Spearman | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| in-sample / validation | 0.466412 | 0.690909 | 0.691318 | 0.403445 | `residual_bank_risk_ettm1_336_192_oof_compare.md` |
| in-sample / test | 0.326715 | 0.572336 | 0.572719 | -0.115545 | same source |
| OOF / validation | 0.466412 | 0.721383 | 0.721840 | 0.433117 | same source |
| OOF / test | 0.326715 | 0.622349 | 0.622737 | -0.125386 | same source |

These are diagnostic MSE values, not probabilistic main-table results.

### 5.6 Published targets, kept separate

| Baseline | Dataset | Published value | What it is | Source |
| --- | --- | ---: | --- | --- |
| MMPD | Weather | CRPS 0.199 | average over horizons 96/192/336/720 | `baseline_targets.md` |
| MMPD | ECL | CRPS 0.191 | average over horizons 96/192/336/720 | `baseline_targets.md` |
| MMPD | Traffic | CRPS 0.202 | average over horizons 96/192/336/720 | `baseline_targets.md` |
| RATD | Weather | CRPS 0.301 | average over horizons 96/192/336, history 168 | `baseline_targets.md` |
| RATD | ECL | CRPS 0.373 | average over horizons 96/192/336, history 168 | `baseline_targets.md` |

These values may be labeled targets or context. They are not protocol-matched 336/192 baselines and never enter the formal win rate.

## 6. Formal probability comparison units

### 6.1 Frozen-definition recount

The frozen baseline list includes PatchTST, Naive Retrieval, No-Retrieval residual diffusion, D3U, RATD, MMPD, and SimDiff. Applying that list literally and including every currently eligible paper-level, protocol-matched baseline gives:

| Dataset | Baseline | CRPS result | CRPS_SUM result | Formal units | R3D wins | Source |
| --- | --- | --- | --- | ---: | ---: | --- |
| ETTm1 | No-Retrieval | `0.286003 < 0.304906` | `0.542630 < 0.571872` | 2 | 2 | `ettm1_full_r3d_vs_mmpd_result.md` |
| ETTm1 | D3U-local | `0.286004 > 0.278857` | `0.542630 < 0.572685` | 2 | 1 | `d3u_ettm1_336_192_result.md` |
| ETTm1 | MMPD-local | `0.286003 > 0.257839` | `0.542630 < 0.546865` | 2 | 1 | `ettm1_full_r3d_vs_mmpd_result.md` |
| **Total** |  |  |  | **6** | **4** | recount from the three rows above |

Thus the literal frozen-definition formal coverage is **4/6 = 66.7%**, which passes the numerical 60% threshold. The numerator is four lower-is-better R3D outcomes; the denominator is all six eligible probability units, with no baseline selected after seeing test results.

This does **not** establish broad external superiority. If the question is restricted to external baselines only, as in the existing `comparison_units_192_audit.md`, No-Retrieval is excluded and the result is **2/4 = 50.0%** against D3U and MMPD. Both rates should be reported with their scope; the 66.7% internal-plus-external rate must not be presented as an external-baseline win rate.

### 6.2 Why other registered baselines form no formal units

| Dataset/baseline group | Reason no formal unit exists |
| --- | --- |
| Weather and ECL, any baseline | R3D is q2048 fixed-query, not paper-level full test |
| Traffic, any baseline | R3D is q64/s4 diagnostic; no paper-level R3D row |
| PatchTST, all datasets | deterministic backbone has no CRPS/CRPS_SUM sample distribution |
| Naive Retrieval | only ETTm1 OOF diagnostic MSE is available |
| RATD | only protocol-mismatched published averages are tracked |
| SimDiff | no matched machine-readable 336/192 results are registered |
| D3U Traffic | no completed tracked result in this audit; moreover it would remain non-formal until paper-level Traffic R3D exists |
| MMPD Weather/ECL/Traffic | tracked values are published averages, not matched local 336/192 rows |

## 7. Paper-ready writing material

### Problem motivation

Retrieval-augmented forecasting often assumes that similar historical windows imply reusable future corrections. Our leakage-safe ETTm1 audit challenges this assumption: history-similarity/residual-consistency correlation changes sign between validation and test, and directly copying retrieved residuals substantially worsens test MSE. This motivates treating retrieved residuals as uncertain evidence rather than deterministic corrections.

### Method contribution

R3D-Diff combines a strong deterministic backbone with conservatively shrunk residual retrieval and a residual diffusion model. Retrieval supplies a guarded prior and uncertainty context, while diffusion represents the remaining conditional uncertainty; validation-only, dataset-specific calibration controls marginal and channel-summed dispersion. The current contribution is the reliability-aware conservative formulation, not a claim that the learned reliability gate is already robust.

### Experimental protocol

We evaluate ETTm1, Weather, ECL, and Traffic with input length 336, primary horizon 192, multivariate features, and 100 forecast samples. Point metrics use the sample mean. Probability quality is measured with ensemble sample CRPS and D3U-style CRPS_SUM, which applies 0.05–0.95 quantiles to the channel-summed series. Retrieval for validation/test queries is restricted to train memory, calibration is selected on validation only, and fixed-query diagnostics are kept separate from full-test paper-level results. (Protocol source: `AGENTS.md`.)

### Result analysis

On the complete ETTm1 test set, Full R3D improves sample CRPS from 0.304906 to 0.286003 and CRPS_SUM from 0.571872 to 0.542630 relative to matched No-Retrieval residual diffusion, while changing sample-mean MSE by only 0.13% (`ettm1_full_r3d_vs_mmpd_result.md`). Against matched D3U and MMPD, however, R3D loses marginal CRPS and wins CRPS_SUM. Weather and ECL show the same Full-R3D-over-No-Retrieval direction on q2048 subsets, but these development-observed subsets are not paper-level evidence.

### Limitations

Paper-level R3D evidence currently exists only for ETTm1, and its external comparison is mixed rather than uniformly superior. Weather and ECL R3D results are fixed-query subsets, Traffic is diagnostic only, SimDiff is missing, and RATD/MMPD paper averages are not protocol-matched substitutes. The learned reliability gate is split-unstable, and calibration may select different configurations for CRPS and CRPS_SUM; both objectives must therefore be reported explicitly.

## 8. Prohibited or currently unsupported wording

Do not write any of the following without new evidence:

- “q512/q2048 results are paper-level/full-test results.”
- “R3D-Diff outperforms all baselines” or “wins on all datasets.”
- “R3D-Diff achieves a 66.7% external-baseline win rate.” The external-only rate is 2/4; 4/6 includes No-Retrieval.
- “Historical similarity is never predictive of residual consistency.” The evidence shows split instability on ETTm1, not a universal impossibility.
- “Conservative shrink is proven optimal/necessary on every dataset.” Current direct shrink evidence is narrow and diagnostic.
- “Residual diffusion alone causes the full gain.” No-Retrieval diffusion is weaker than Full R3D on available comparisons, and there is no paper-level deterministic probabilistic ablation.
- “The learned reliability gate is a central successful contribution.” Current evidence is neutral/negative and split-unstable.
- “Oracle Retrieval” or “Oracle Reliability” is a deployable baseline.
- “The MMPD Weather/ECL/Traffic or RATD averages are matched 336/192 results.” They are published targets with different aggregation/protocols.
- “Weather/ECL R3D beats matched D3U.” The current comparisons use q2048 R3D versus full-test D3U on different query sets and are directional only.
- “One calibration setting jointly optimizes CRPS and CRPS_SUM.” Metric-specific selection must be shown even when the selected configuration happens to coincide.
- “D3U Traffic is complete” or any numerical claim about it until a tracked, independently verified result is committed by its owning task.
- Any test-driven selection of checkpoint, scale grid, noise rule, model structure, or baseline set.

## 9. Evidence-gap priorities after D3U Traffic completes

1. **ECL paper-level Full R3D plus equal-budget No-Retrieval full test — highest impact.** ECL already has q2048 wins over No-Retrieval (`ecl_192_q2048_no_retrieval_result.md`) and directional wins over a complete matched D3U baseline. A full 5,069-query R3D result (`d3u_ecl_336_192_result.md` gives the full-test row count) would convert four currently non-formal units—two versus No-Retrieval and two versus D3U—if both sides are completed under equal validation-only calibration. This is a long artifact-dependent GPU sampling/scoring stage and requires fresh explicit user authorization.
2. **Predeclare the post-Traffic comparison table before reading new test-driven choices — highest no-GPU priority.** Freeze which datasets, baselines, metrics, calibration budgets, and failure handling will count. Update manuscript tables only from committed metrics. This is lightweight and needs no GPU.
3. **Decide whether Traffic R3D deserves staged escalation.** Completion of D3U Traffic alone creates no formal unit because Traffic R3D remains q64/s4 diagnostic. A predeclared q512 gate could precede a paper-level full test, but any new sampling or full-test evaluation is a long GPU/artifact task requiring explicit authorization.
4. **Add a matched SimDiff anchor only after the ECL decision.** SimDiff is the largest external coverage hole, but new baseline setup/training/download is a long task and must be explicitly authorized. Start with one predeclared dataset rather than a broad sweep.
5. **Weather paper-level R3D is lower priority.** Fixed-query R3D loses sample CRPS to matched D3U directionally even though it wins CRPS_SUM; without a validation-only model change that passes a smaller predeclared gate, a costly full test has weaker expected value.
6. **Repeat OOF retrieval-risk audits without GPU where tracked predictions are sufficient.** Cross-dataset OOF diagnostics would most directly test the motivation's generality. This is no-GPU work only if the necessary small tracked predictions already exist; generating residual banks or accessing ignored memory artifacts would require a separately authorized artifact-stage task.

Experiments to defer until the primary 192 evidence is stronger: additional horizons 96/336/720, broad RATD/MMPD/SimDiff sweeps, appendix baselines such as NsDiff/MATSD/CNDiff/TSDiff/TimeBridge/ARMD/RDIT, and promotion of the learned gate. Long training, sampling, scoring over ignored caches, downloads, or full-test runs always require renewed explicit user authorization under the workspace policy.

## 10. Audit conclusion

The current evidence supports the problem diagnosis and an ETTm1 paper-level retrieval contribution over No-Retrieval residual diffusion. It also supports a cautious statement that R3D trades stronger joint/channel-sum calibration against weaker marginal CRPS relative to the two matched external baselines on ETTm1. The literal frozen-baseline formal rate is `4/6 = 66.7%`, but the external-only rate is `2/4 = 50.0%`; neither should be used to imply all-dataset superiority. The most consequential missing evidence is paper-level ECL R3D/No-Retrieval, followed by any paper-level Traffic R3D row and a matched SimDiff anchor.
