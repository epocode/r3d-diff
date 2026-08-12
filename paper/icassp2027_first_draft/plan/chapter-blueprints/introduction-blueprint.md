# Introduction Blueprint

### Paragraph 1
- Role: context and method landscape.
- Main claim: multivariate probabilistic forecasting must retain an accurate
  location while modeling uncertainty, and diffusion and retrieval offer
  complementary tools.
- Evidence IDs: DDPM, TimeGrad, D3U, NsDiff, TEDM, RATD, RAFT.
- Contrast or transition: residual retrieval creates a transferability problem
  not resolved by history similarity alone.
- Forbidden content: paper-by-paper enumeration and claims of universal
  retrieval failure.

### Paragraph 2
- Role: concrete failure diagnostic.
- Main claim: the leakage-safe ETTm1 diagnostic shows that naive residual
  transfer can fail under distribution shift.
- Evidence IDs: OOF diagnostic values in `plan/evidence-map.md`.
- Contrast or transition: retrieval should be treated as fallible evidence.
- Forbidden content: presenting the diagnostic as a universal theorem or as the
  construction of the final residual memory.

### Paragraph 3
- Role: method thesis.
- Main claim: R3D-Diff modulates a retrieved residual prior with disagreement
  and concentration and conditions residual diffusion on evidence uncertainty.
- Evidence IDs: method equations and code traceability.
- Contrast or transition: the design protects the forecast location when local
  residual evidence is inconsistent.
- Forbidden content: calibrated posterior-trust, Bayes-optimality, or universal
  contraction claims.

### Paragraph 4
- Role: contributions and verified outcome.
- Main claim: the paper contributes the diagnostic, a reliability-aware
  retrieval-diffusion design, and a common raw-sample evaluation whose table
  shows four first-place CRPS_SUM values, three second-place marginal CRPS
  values, and eight point improvements over PatchTST.
- Evidence IDs: probability and point tables.
- Contrast or transition: aggregate accuracy and point preservation are the
  supported contribution boundary.
- Forbidden content: repeated limitation lists, single-seed weakness framing,
  average-SOTA claims, or unqualified full-joint recovery.
