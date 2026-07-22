# Next Task: Single-Seed Submission Evidence-Matrix Audit

## Objective

Complete exactly one lightweight audit of the current paper evidence under the user-directed one-training-seed policy. Build a dataset/method/metric matrix showing which protocol-matched results are complete, missing, diagnostic-only, literature-target-only, or blocked; identify the minimum remaining experiments needed for a coherent initial submission without proactively adding training seeds; and freeze reporting labels and caveats. Do not launch experiments in this stage.

The equivalent sample-I/O code optimization is complete. Do not turn its microbenchmark into an end-to-end speed claim; any GPU timing requires a separately authorized bounded preflight and is not part of this audit.

## Authoritative Policy

- `r3ddiff_analysis/single_seed_submission_policy_v1.json` is the current initial-submission seed policy.
- Expensive learned experiments use one training seed; Traffic uses seed `2021`.
- Seeds `2022/2023` are deferred to rebuttal only if reviewers explicitly request seed variance, subject to fresh audit and confirmation.
- Paper disclosure must state: one training seed, 100 probabilistic samples per test window, training-seed variance not estimated.
- Existing artifact evidence labels and historical test-exposure disclosures remain unchanged.

## Required Audit

1. Inventory ETTm1, Weather, ECL, and Traffic at `336 -> 192` for PatchTST, Naive Retrieval, No-Retrieval diffusion, Full R3D, D3U, RATD, MMPD, and SimDiff.
2. For each available number, classify it as protocol-matched single-seed result, diagnostic/fixed-query result, historically exposed result, or literature target.
3. Verify raw/calibrated availability, metric-specific calibration labels, query coverage, sample count, and MSE/MAE point gate.
4. Do not count published averages as protocol-matched comparisons and do not select additional baselines based on favorable test outcomes.
5. Identify the smallest remaining single-seed experiment set needed to support the paper's main claims and probability-comparison-unit accounting.
6. Produce a lightweight report and exact next single experiment/audit recommendation. Any long run remains separately confirmation-gated.

## Prohibitions

- No training, sampling, scoring over large caches, baseline download, dataset change, or large-artifact mutation.
- No seed `2022/2023` launch before an explicit rebuttal-driven decision.
- No test-driven retuning or relabeling of diagnostic artifacts as prospective/multi-seed evidence.
- Do not claim training-seed variance from the 100 probabilistic forecast samples.

## Definition Of Done

- A compact evidence matrix and gap report are committed.
- The report distinguishes deployable baselines, oracle analysis, diagnostic evidence, literature targets, and protocol-matched single-seed comparisons.
- `CURRENT_STATE.md`, `NEXT_TASK.md`, and `experiment_log.md` remain accurate, and the next task names exactly one bounded goal.
