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

## 2026-08-11 - Method derivation consolidation

- **Stage**: S2 method revision through S5 review and verification.
- **Status**: revision complete and verified; awaiting user review.
- **Objective**: restore a rigorous reviewer-facing derivation without mechanically reinstating all earlier equations; preserve the model figure and numeric-format fix.
- **Task packet**: `plan/task-packets/method-derivation-consolidation.md`.
- **Locked argument**: exact residual-density reduction, local empirical residual evidence, risk-derived reliability constraint, reliability-conditioned diffusion, and exact ensemble-location identity.
- **Spec compliance review**: pass. The overview figure remains in place; the nine displayed formula groups implement the locked argument; the old score identity and full DDIM recurrence were omitted intentionally; no table, value, or eligibility statement changed.
- **Quality review**: pass. Exact identities, the assumption-dependent shrinkage optimum, and the implemented heuristic are explicitly separated. The Method does not claim posterior trust, universal contraction, denoiser attainment, exact finite-step sampling, or theoretical point non-regression.

### Capability-use audit

- Required skills: personal context, paper orchestration, writing chapters, writing core, LaTeX output, PDF inspection, peer review, and verification.
- Skills actually used: all required skills, plus primary-source lookup for the missing DDIM citation.
- Inputs consumed: current manuscript and figure, the recovered strict Method revision, paper plan, retrieval/training code, compact validation/test samplers, frozen protocol, and the DDIM OpenReview record.
- Inputs not used and why: raw sample arrays and checkpoints were unnecessary for formula-to-code verification; the full score identity, covariance derivation, and stepwise DDIM recurrence were omitted because they weakened the central reliability narrative under the page limit.
- Artifacts produced: revised Method, DDIM bibliography entry, formula-to-code traceability table, updated method-to-experiment traceability, task packet, peer-review record, verification report, and rebuilt PDF.
- Verification run: exact rational risk-optimum checks; finite-ensemble identity test; eight code-symbol trace checks; label/reference and leading-zero scans; style check; clean `latexmk` build; zero-warning log scan; PDF text/font/page audit; and 180-dpi visual review of all four pages.
- Remaining risk: the disagreement-to-risk mapping is deliberately heuristic and lacks a dedicated comparison among every possible reliability functional; the final ICASSP 2027 author kit is still unavailable.

## 2026-08-11 - Theory and evidence-boundary revision

- **Stage**: S2 method revision and S3 experiment planning.
- **Status**: manuscript revision and experiment plan complete; awaiting user review.
- **Objective**: add an empirical-Bayes prototype, exact excess-risk identity, conservative-gate interpretation, frozen hyperparameter disclosure, and a precise boundary between CRPS_SUM evidence and full joint-distribution evidence without inventing new experimental results.
- **Task packet**: `plan/task-packets/theory-and-evidence-boundary-revision.md`.
- **Current evidence boundary**: all reported probability results remain raw, single-seed, 100-sample results; pending ablations, repeated seeds, calibration diagnostics, joint scores, and efficiency profiles are planning artifacts only.
- **Spec compliance review**: pass. Every requested writing-only improvement is present; existing numerical results and table emphasis are unchanged.
- **Quality review**: pass with experimental risks. Exact, model-dependent, proxy-equality, and heuristic statements are separated; the remaining component, dependence, robustness, and efficiency claims are not presented as resolved.

### Capability-use audit

- Required skills: personal context, paper orchestration, writing chapters, experiment-results planning, statistical analysis, writing core, LaTeX output, peer review, PDF inspection, and verification.
- Skills actually used: all required skills. No figure-generation skill was used because the new reliability and sensitivity figures remain data-free plans.
- Inputs consumed: current four-page manuscript, method/code traceability, tracked ETTm1/Weather/ECL/Traffic frozen protocols, raw-score summaries, model implementation, reviewer feedback, and existing paper plan.
- Inputs not used and why: ignored raw sample arrays and checkpoints were not needed for writing or configuration verification; new metrics were not computed because the user requested writing fixes before experiments.
- Artifacts produced: revised Method/Experiments/Abstract/Conclusion, a frozen-configuration disclosure, experiment protocol, table/figure data contracts, updated traceability, peer-review record, verification report, and rebuilt PDF.
- Verification run: rational algebra and Gaussian posterior checks; exponential-order check; source/config trace; claim and contamination scans; style check; label/reference scan; clean LaTeX/BibTeX build; page/font/text audit; and final four-page 180-dpi visual review.
- Remaining risk: disagreement and concentration still lack direct empirical validation; the full joint law, calibration robustness, training-seed variance, and Traffic overhead remain unmeasured; the official ICASSP 2027 author kit remains unavailable.
