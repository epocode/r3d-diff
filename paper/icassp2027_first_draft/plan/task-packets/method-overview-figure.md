# Task Packet: Method Overview Figure

- Scope: insert the editable PPTX second-slide model overview into the paper and add a concise overview subsection at the start of the Method section.
- Stage: S2 Method and S5 verification.
- Files to read: `main.tex`, `sections/method.tex`, the existing paper plan, the PPTX second-slide render, `tools/train_r3ddiff_v0.py`, and `tools/train_r3ddiff_standard.py`.
- Files allowed to edit: `main.tex`, `sections/method.tex`, `figures/r3ddiff_overview.png`, figure manifests, method planning records, and verification/progress records.
- Required skills: paper orchestration, writing chapters, writing core, LaTeX output, presentations, PDF inspection, verification, and GitHub publishing.
- Evidence/data inputs: model equations and implementation only; the overview is conceptual and introduces no new empirical values.
- Required artifacts: a full-width architecture figure, a `Model overview` subsection, an in-text figure reference, an informative caption, and a rebuilt manuscript PDF.
- Required argument chain: history and frozen backbone -> train-only residual retrieval -> reliability-constrained evidence -> conditional residual diffusion -> residual ensemble added to the deterministic forecast.
- Rejection checks: no claim that residual diffusion or retrieval guidance is newly invented; no test-time future access; no implication that disagreement is discarded when the retrieved prior is shrunk; no architecture dimensions or unfrozen hyperparameters; no contradiction between solid/dotted paths and the text.
- Validation commands: clean `latexmk` build, LaTeX warning scan, PDF page/font audit, Poppler rendering, per-page visual inspection, image-dimension check, and manuscript contamination/style scans.

