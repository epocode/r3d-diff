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
