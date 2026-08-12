# Task Packet: Submission Narrative Optimization

- Scope: revise the existing four-page manuscript across the title, abstract,
  introduction, method terminology, experiments, point table, and conclusion so
  that verified strengths are stated directly and internal audit language is
  removed.
- Stage: S5 review and targeted cross-section revision; this is not a new
  full-paper draft or a change to the locked chapter architecture.
- Files to read: current manuscript sources, probability/point/mechanism tables,
  evidence map, experiment protocol, method--experiment traceability, and the
  tracked SimDiff/SARAF result and provenance records.
- Files allowed to edit: `main.tex`, `sections/*.tex`,
  `tables/point_results.tex`, `tables/probability_results.tex`,
  `references.bib`, `AUTHOR_CHECKLIST.md`, and directly related files under
  `plan/` and `tables/table-schema.md`.
- Required skills: personal context, research-writing routing, paper
  orchestration, evidence-driven writing, experiment-results planning, writing
  core, writing chapters, LaTeX output, peer review, PDF inspection, and
  verification.
- Evidence/data inputs: four probability-table rankings, four PatchTST/R3D
  point pairs, tracked SimDiff point results, SARAF result record, and the
  existing theoretical derivation.
- Required artifacts: revised LaTeX sources, revised planning contracts,
  peer-review record, verification record, and rebuilt stable PDF.
- Rejection checks: do not invent Traffic values; do not present CRPS_SUM as
  full-joint recovery; do not describe single-seed evaluation as a limitation or
  require multi-seed reruns; keep seed 2021 only as a reproducibility setting;
  do not promote unresolved or diagnostic evidence through prose; do not leave
  internal terms such as `eligibility metadata`, `probability denominator`,
  `campaign`, or `gate` in the manuscript.
- Validation commands: clean LaTeX/BibTeX compilation; source and PDF-text scans;
  numeric/ranking checks; page/font/log inspection; rendered-page visual review;
  Git diff review restricted to the authorized manuscript task.
