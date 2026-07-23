# Standard Test Reporting Policy

Decision date: `2026-07-23`

## Current reporting rule

R3D-Diff now follows the normal reporting convention used in time-series
forecasting: a complete benchmark test result is a valid standard evaluation
when the model is trained without test data, the checkpoint and all
hyperparameters are chosen using train/validation data only, probability
spread calibration is selected using validation data only, and the frozen
configuration is then evaluated on the complete test split.

Merely having seen benchmark-level test metrics elsewhere in the project does
not by itself invalidate a newly frozen, train/validation-only evaluation.
Project reports must not describe such a standard evaluation as “historically
exposed” or exclude it from paper consideration for that reason alone.

## What still disqualifies a result

- Training, checkpoint selection, retrieval selection, or calibration reads
  test targets.
- A test result is used to change the model, checkpoint, power, spread scales,
  noise, stopping rule, or metric-specific choice.
- Coverage is incomplete, identities do not bind, or the comparison protocol
  differs materially.
- A fixed-query pilot or diagnostic run is presented as a complete full-test
  result without an independently justified protocol upgrade.
- A published paper average is counted as a locally protocol-matched result.

## Existing artifact metadata

Completed artifacts remain immutable. Older metadata fields that encoded a
more restrictive project-specific exposure policy are retained only as legacy
audit fields; they no longer determine current paper eligibility and should
not be repeated as the description of the result.

The current reporting term is:

`single_seed_protocol_matched_standard_test_evidence`

The paper must still disclose that results use one training seed, that each
test window uses 100 probabilistic samples, and that training-seed variance is
not estimated. Full R3D and No-Retrieval must continue to receive equal
validation-selection and calibration budgets.
