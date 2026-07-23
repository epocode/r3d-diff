# Single-Seed Initial-Submission Policy

Decision date: `2026-07-22`

## Decision

For the current initial paper submission, expensive learned experiments use one training seed. Traffic uses the completed seed `2021` model. Seeds `2022/2023` are not planned before initial submission and are deferred to rebuttal only if reviewers explicitly request training-seed variance or robustness evidence.

This is a user-directed reporting and compute-budget decision. It does not
retroactively change frozen experiment artifacts or erase the historical
three-seed protocol. Paper eligibility now follows
`standard_test_reporting_policy_v1.json`: train/test isolation,
validation-only selection/calibration, a frozen configuration, complete test
coverage, and protocol matching determine whether a standard test result can
be reported. Older restrictive artifact flags remain immutable audit metadata
but do not control current paper eligibility.

## Required Paper Disclosure

Use an explicit statement equivalent to:

> Results use one training seed and 100 probabilistic samples per test window; training-seed variance is not estimated.

The paper may include a qualifying result as disclosed single-seed,
protocol-matched standard-test evidence. It must not describe it as a
multi-seed stability result or evidence that estimates training-seed
variance. Prior project awareness of benchmark metrics is not, by itself, a
disqualifier and is not a required exposure disclosure.

The `100` forecast samples per query quantify the predictive distribution and Monte Carlo estimate; they do not replace independent model-training seeds.

## Fairness And Rebuttal Boundary

- Newly run learned methods should receive the same one-training-seed budget where protocol-matched comparison is claimed.
- Full R3D and No-Retrieval still require equal validation and calibration budgets.
- Published paper values remain literature targets unless they are protocol matched.
- Test outcomes cannot change architecture, checkpoint selection, power, scales, noise, early stopping, or tie rules.
- If a reviewer requests multi-seed evidence, seeds `2022/2023` may be added only with the current configuration frozen, after a new resource audit and explicit launch confirmation.
- Rebuttal completion is contingent on the response deadline and available compute; the project must not promise those runs as already available.

## Protocol Relationship

`traffic_standard_validation_protocol_v1.json` remains an immutable historical three-seed protocol. Its multi-seed completion requirement is deferred, not silently satisfied or deleted. For the initial submission, `single_seed_submission_policy_v1.json` is the authoritative current reporting policy.

The standard-test interpretation is governed by
`standard_test_reporting_policy_v1.json` and
`standard_test_reporting_policy_2026-07-23.md`.
