# Baseline Reproduction Completeness at 336/192

Updated: `2026-08-10`

## Counting rule

Per the user's current instruction, a baseline counts as **reproduced** when
there is locally verifiable implementation/execution evidence for the method,
even if its four-dataset coverage, full-test coverage, protocol fidelity, or
paper/comparison eligibility is incomplete. This method-level label does not
promote diagnostics, point-only outputs, or unresolved evidence into the
formal probability denominator.

Under this rule, all `10/10` frozen baseline methods are reproduced. Across
the four datasets, `37/40` method-dataset cells contain some local evidence;
the only absent cells are Naive Retrieval on Weather, ECL, and Traffic.

Legend: `F` = complete full-split result; `D` = partial/fixed-query diagnostic;
`P` = complete point-only result; `A` = deterministic backbone anchor;
`—` = no local result.

## Coverage matrix

| Role | Baseline | ETTm1 | Weather | ECL | Traffic | Method reproduced? | Important boundary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Probability | D3U | F raw-100 | F raw-100 | F raw-100 | F raw-100 | Yes | Four full matched probability rows |
| Probability | NsDiff | F raw-100 | F raw-100 | F raw-100 | F raw-100 | Yes | Four complete frozen tests and standardized rescoring |
| Probability | RATD | F raw-100 | F raw-100 | D q128 raw-100 | D q32 raw-100 | Yes | Adapter reproduction, not faithful official RATD; ECL/Traffic are ineligible diagnostics |
| Probability | TEDM | F raw-100 | F raw-100 | F raw-100 | F raw-100 | Yes | Four full campaigns exist, but result metadata leave `paper_level_eligible=null` |
| Internal | PatchTST backbone | A | A | A | A | Yes | MSE/MAE anchor only; no probability ensemble |
| Internal | Naive Retrieval | D | — | — | — | Yes | Only ETTm1 OOF/fixed-query harm diagnostic exists |
| Internal | Residual Diffusion without Retrieval | F raw-100 | F raw-100 | D q2048 raw-100 | F raw-100 | Yes | ECL is fixed-query rather than full split |
| Point-only | RAFT | P | P | P | P | Yes | Full MSE/MAE coverage; excluded from probability denominator |
| Point-only | SimDiff | P | P | P | P | Yes | Full MSE/MAE coverage; probabilistic semantics not audited |
| Point-only | SARAF | P | P | P | P | Yes | Full MSE/MAE coverage; excluded from probability denominator |

## Probability baseline details

- D3U has full raw 100-sample results for all four datasets under
  `r3ddiff_analysis/d3u_matched_336_192/`; the tracked summaries are
  `d3u_{ettm1,weather,ecl,traffic}_336_192_metrics.json`.
- NsDiff has complete full-test coverage for all four datasets under
  `r3ddiff_analysis/nsdiff_matched_336_192/`. The verified row counts are
  ETTm1 `11329`, Weather `10348`, ECL `5069`, and Traffic `3317`.
- RATD has complete adapter full tests for ETTm1 (`11329/11329`) and Weather
  (`10348/10348`). ECL has a frozen `128/5069` query diagnostic and Traffic a
  frozen `32/3317` query diagnostic. Both diagnostic rows explicitly set
  `paper_level_eligible=false` and `comparison_unit_eligible=false`.
- TEDM's restored campaign status is `four_dataset_frozen_test_complete`.
  Each dataset has full raw 100-sample test metrics and full row coverage.
  The per-dataset result metadata use `paper_level_eligible=null`; therefore
  this audit counts TEDM as reproduced but does not independently certify its
  rows for the formal probability comparison registry.

## Point-only details

- RAFT, SimDiff, and SARAF each cover all four full test splits under the
  matched `336/192/M`, seed-2021 protocol.
- RAFT and SARAF campaign summaries are tracked in
  `raft_matched_336_192_result_2026-08-01.json` and
  `saraf_matched_336_192_result_2026-08-01.json`.
- SimDiff authoritative MSE/MAE records are retained in the restored campaign
  result files and the `2026-07-30` experiment-log stage. Its full coverages
  are `11329/11329`, `10348/10348`, `5069/5069`, and `3317/3317`.
- These three methods remain point-only. Their completion does not add CRPS or
  CRPS_SUM comparison units.

## Internal-control details

- PatchTST predictions/backbone metrics exist for all four datasets and serve
  the 1% point non-regression gate.
- Residual Diffusion without Retrieval has full raw-100 results for ETTm1,
  Weather, and Traffic. ECL has q2048 fixed-query evidence only.
- Naive Retrieval is reproduced only as an ETTm1 diagnostic: OOF test MSE
  rises from the base `0.326715` to `0.622349`. No Weather, ECL, or Traffic
  result exists.

## Final disposition

- Operational reproduction status requested by the user: **complete, 10/10
  methods**.
- Any-local-evidence dataset cells: **37/40**.
- Full four-dataset coverage: D3U, NsDiff, TEDM, PatchTST, RAFT, SimDiff, and
  SARAF.
- Partial four-dataset coverage: RATD and No-Retrieval.
- Single-dataset diagnostic only: Naive Retrieval.
- Formal probability eligibility must continue to be decided per dataset and
  evidence class; the method-level reproduced label does not override it.
