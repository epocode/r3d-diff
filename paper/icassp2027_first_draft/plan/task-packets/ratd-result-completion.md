## Task Packet

- Scope: move the existing RATD-A ECL result into the main probability table, retain the existing ETTm1/Weather values, and mark both Traffic probability metrics as pending real training results.
- Files to read: `tables/probability_results.tex`, `tables/ratd_diagnostics.tex`, `sections/experiments.tex`, the existing RATD result summaries, and the paper planning records.
- Files allowed to edit: the probability/diagnostic tables, `sections/experiments.tex`, affected planning/review records, and the rebuilt PDF.
- Required skills: paper orchestration, experiment-results planning, LaTeX output, peer review, and verification.
- Evidence/data inputs: ETTm1 `0.6631/1.0927`, Weather `0.3635/0.6132`, and ECL `0.3427/0.2874`, all reported as CRPS/CRPS_SUM from raw 100-sample ensembles; no completed Traffic value is authorized.
- Required artifacts: a main table containing the three available RATD-A dataset results and explicit Traffic `TBD` cells; bold/underline first- and second-place marking; prose consistent with that table; no stale displayed Traffic failure result; rebuilt manuscript PDF.
- Rejection checks: do not invent or estimate Traffic values; do not describe `TBD` as a result; do not relabel the RATD adapter as an official reproduction; keep a source-only submission-blocking TODO that requires replacing the temporary ECL values after full-test evaluation; do not alter non-RATD metrics; do not assign a rank marker contrary to numeric ordering.
- Validation commands: source-value scan, non-RATD table comparison, unresolved-reference/warning scan, clean LaTeX build, PDF text/page/font audit, and rendered-page visual inspection.
