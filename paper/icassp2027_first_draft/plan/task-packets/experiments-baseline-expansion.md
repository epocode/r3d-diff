# Task Packet: External Probability Baseline Expansion

- Scope: revise the probability tables and experiment discussion to include TEDM and RATD without changing the paper's core claim.
- Files to read: `plan/evidence-map.md`, `plan/experiment-protocol.md`, `sections/experiments.tex`, `tables/probability_results.tex`, repository baseline audit records.
- Files allowed to edit: experiment-related manuscript, table, README, checklist, and plan/audit files.
- Required skills: paper orchestration, experiment-results planning, writing chapters, writing core, LaTeX output, verification.
- Evidence inputs: full raw-100 TEDM results on four datasets; full RATD adapter results on ETTm1/Weather; RATD q128 ECL and q32 Traffic diagnostics.
- Required artifacts: expanded full-test table, separate diagnostic table, revised eligibility wording, compiled PDF, verification report.
- Rejection checks: no diagnostic promoted to a full-test row; no RATD adapter called an official faithful reproduction; no TEDM row counted as formally eligible while metadata remain null; no unsupported significance claim.
- Validation commands: clean `latexmk` build, warning scan, page/font inspection, source-value audit, PDF text extraction.
