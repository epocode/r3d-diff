# Writing Notes

- The user selected the editable second slide of `模型结构图_双页复刻版.pptx` as the paper's model overview.
- Preserve the three-stage visual narrative: deterministic anchor, reliability-aware retrieval, and residual diffusion/forecasting.
- Place the figure at the start of the Method section and explain it through an input-to-output flow.
- Keep the manuscript's restrained reliability story and existing evidence boundaries unchanged.
- For the Method repair, prefer a short closed derivation over restoring every earlier equation. The core chain is residual translation, local empirical retrieval, risk-motivated reliability modulation, conditional diffusion, and exact finite-ensemble location control.
- Treat the oracle shrinkage coefficient as an assumption-dependent prototype and the exponential/selectivity reliability as an implemented monotone proxy, not an estimator of posterior trust.
- The Gaussian hierarchy supplies a reviewer-facing Bayes/empirical-Bayes prototype only; the implemented disagreement and concentration are not fitted moment estimators.
- CRPS_SUM evaluates the channel-sum projection and must not be described as full joint-distribution recovery before dependence-sensitive rescoring is available.
- The frozen configurations differ: ETTm1 uses global prior scaling, while Weather, ECL, and Traffic use element-adaptive reliability. Design the full component ablation around Weather rather than implying one reliability form produced all four rows.
- Do not frame the reported seed count as a manuscript limitation or require multi-seed reruns for submission; seed 2021 remains only a reproducibility setting. Avoid significance claims that would require repeated training campaigns.
