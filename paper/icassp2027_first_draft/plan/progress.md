# Progress

- [x] Story confirmed by user.
- [x] Current repository state and eligible evidence audited.
- [x] ICASSP 2027 page policy checked; author-kit availability recorded.
- [x] Chapter architecture, evidence map, introduction blueprint, protocol, traceability, table schema, and figure manifest frozen.
- [x] Major chapters drafted by fresh owners and integrated by the controller.
- [x] Integrated LaTeX compiled; layout, fonts, page count, references, and numeric claims verified.
- [x] First draft committed to `paper/icassp2027-first-draft`.
- [x] TEDM and RATD evidence incorporated with full-test/diagnostic eligibility separation.

## 2026-08-09 - External probability baseline expansion

- **Stage**: S3 experiments to S5 verification.
- **Status**: manuscript revision complete; awaiting remote branch update.
- **Spec compliance review**: pass. TEDM and RATD are both visible; no fixed-query row is presented as a full test; RATD remains adapter-labeled; TEDM remains eligibility-marked.
- **Quality review**: pass. Probability, diagnostic, point, and mechanism tables occur before the conclusion; the result discussion retains the marginal-CRPS negative result and the single-seed limitation.

### Capability-use audit

- Required skills: paper orchestration, experiment-results planning, writing chapters, writing core, LaTeX output, PDF inspection, verification, GitHub publishing.
- Skills actually used: all required writing/layout/verification skills; GitHub publishing is the remaining delivery step.
- Inputs consumed: current manuscript, baseline completeness audit, CURRENT_STATE, TEDM campaign completion record, RATD full/diagnostic result records, frozen protocol.
- Inputs not used and why: ignored raw sample arrays and checkpoints were unnecessary because tracked result records contain the required values and provenance.
- Artifacts produced: expanded probability table, RATD diagnostic table, revised experiment discussion, updated planning/audit files, rebuilt PDF.
- Verification run: clean latexmk build; warning scan; 180-dpi Poppler review; font/page audit; full-precision reduction recomputation; source-value and claim-boundary scans.
- Remaining risk: TEDM `paper_level_eligible` remains null and ICASSP 2027 author kit remains unavailable; neither is silently resolved in the manuscript.

## 2026-08-11 - Method overview figure and section

- **Stage**: S2 method to S5 verification.
- **Status**: revision complete and verified; ready for GitHub branch update.
- **Spec compliance review**: pass. The selected PPTX second slide is included as a full-width figure at the start of Method, the figure is referenced in the new overview subsection, and training-only versus shared paths are explained.
- **Quality review**: pass. The new prose follows an input-to-output argument, preserves the reliability-constrained story, introduces no unsupported numbers or citations, and does not claim residual diffusion or retrieval guidance as the novelty.
- **User confirmation**: pending review of the published revision.

### Capability-use audit

- Required skills: GitHub orientation/publishing, presentations, paper orchestration, writing chapters, writing core, LaTeX output, PDF inspection, and verification.
- Skills actually used: all required skills; GitHub connector publishing follows the local validation gate.
- Inputs consumed: the editable PPTX and both slide renders, current Method/Introduction/main files, the paper plan, `tools/train_r3ddiff_v0.py`, `tools/train_r3ddiff_standard.py`, repository rules, and current state summaries.
- Inputs not used and why: raw sample arrays, checkpoints, and external literature were unnecessary because the task adds a conceptual method overview and no new empirical or prior-work claim.
- Artifacts produced: `figures/r3ddiff_overview.png`, the `Model overview` subsection and figure caption, figure provenance records, the task packet, and a rebuilt four-page PDF.
- Verification run: clean LaTeX/BibTeX build; diff and whitespace checks; image dimension/SHA/effective-resolution checks; page/font/log audit; 180-dpi Poppler render and four-page visual review; method contamination scan.
- Remaining risk: the figure is rasterized at 260 ppi in the PDF and contains dense small labels; it remains legible at full-page width but should not be reduced to one column. ICASSP 2027's final author kit is still unavailable.

## 2026-08-11 - Leading-zero normalization

- **Stage**: S5 format verification.
- **Status**: manuscript numeric formatting normalized, rebuilt, and verified.
- **Scope**: add a leading zero to every decimal with magnitude below one in manuscript prose and Tables 1--4; preserve values, precision, emphasis, and table semantics.

### Capability-use audit

- Required skills: LaTeX output, PDF inspection, verification, and GitHub orientation.
- Skills actually used: LaTeX output, PDF inspection, verification, GitHub orientation, and repository-safe isolation.
- Inputs consumed: all manuscript `.tex` files, the current PDF, repository rules, and the existing paper verification record.
- Inputs not used and why: experiment artifacts and external sources are unnecessary because no numeric value or scientific claim is changing.
- Artifacts produced: normalized manuscript sources and a rebuilt four-page PDF.
- Verification run: full-source scan found zero bare-leading decimals; normalized numeric-token comparison found no value changes; clean `latexmk` build passed; log audit found no overfull boxes or unresolved references; PDF text extraction confirmed the normalized values; all four pages passed 180-dpi visual review.
- Remaining risk: none introduced by this formatting change; the existing author-kit and eligibility caveats are unchanged.
