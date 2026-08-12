# Verification Report

Verified on 2026-08-11 from paper-branch base `dc2a2d4`, repository evidence at `19527725bd2ca85eeeaefc678165eb32160a9237`, and the restored-baseline merge record `d41c39210a6e5d1fe77634b1881dc55108427652`.

## Build and layout

- Clean `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- PDF pages: 4 on US Letter; technical content remains within the four-page limit, with the concluding discussion, declarations, and references sharing page 4.
- Log audit: no undefined citations/references, overfull or underfull boxes, warnings, fatal errors, or missing assets.
- Model overview: slide-2 render appears at the top of page 2 across both columns; effective resolution is 260 ppi. Caption, training-only paths, and section reference are visible without clipping.
- Poppler rendering: all pages rendered and visually inspected at 180 dpi; no clipping, overlap, broken glyphs, table overflow, or floats placed after the conclusion.
- Font audit: all listed manuscript fonts are embedded and subsetted.
- Stable PDF SHA256: `6dbf2b5d231ad9eb284902aff63a37d0800a38aa96cb42dbf55563f0691f1319`.
- Abstract: 146 words, within the latest public Paper Kit's approximate 100–150 word guidance.

## Method derivation checks

- The Method contains approximately 1,300 English words and nine numbered formula groups from residual-density translation through finite-ensemble mean preservation.
- Exact rational checks confirm that the displayed scalar risk coefficient has zero derivative and positive curvature for positive second moments.
- A 100-sample numerical check confirms the location identity to maximum absolute error `2.22e-15`.
- Formula-to-code scans pass for weighted retrieval, absolute disagreement, query-adaptive reliability, element-adaptive reliability, cross-channel uncertainty, channel-mixed noise, noised-prior initialization, and prior-centering.
- Label/reference scans find no duplicate labels or unresolved references. PDF text extraction contains no leaked LaTeX command words such as `sqrt` or `mathbf`.
- The future target appears only in training-only residual construction; the inference path uses the history and fixed training memory.
- The DDIM citation metadata were verified against the primary ICLR/OpenReview record and the reference is present in the compiled PDF.

## Numeric checks

Recomputed R3D-Diff relative CRPS_SUM reduction versus D3U from full-precision source rows:

| Dataset | Reduction |
| --- | ---: |
| ETTm1 | 4.9277% |
| Weather | 3.8907% |
| Electricity | 2.6896% |
| Traffic | 9.4145% |

Rounded manuscript claims (4.93%, 3.89%, 2.69%, 9.41%) match. Every point MSE/MAE pair is below its frozen PatchTST backbone; the 1% non-regression statement therefore passes without relying on rounding.

All manuscript decimals with magnitude below one now include a leading zero. A source scan over every `.tex` file and a layout-preserving PDF text scan both found zero remaining bare-leading decimals. Normalizing both the old and new numeric tokens to the same canonical form produced an empty diff, confirming that values and precision were not changed. The added characters produced no overfull boxes, table clipping, or page-count change.

Added external rows were checked against tracked authoritative records:

- RATD-A full tests: ETTm1 `0.6631/1.0927`, Weather `0.3635/0.6132` (CRPS/CRPS_SUM).
- RATD-A diagnostics: Electricity q128 `0.3427/0.2874`, Traffic q32 `11.5862/19.8099`.
- TEDM full campaigns: ETTm1 `0.7628/0.8184`, Weather `0.6559/0.3763`, Electricity `0.7048/0.7708`, Traffic `0.6720/0.8193`.

## Claim and boundary checks

- No “state of the art” or statistical-significance claim.
- Marginal CRPS losses versus D3U stated explicitly.
- PICP90 is reported as coverage with a nominal target, not minimized.
- RATD full ETTm1/Weather rows are labeled as an adapter reproduction; reduced-query ECL/Traffic rows are separated and excluded from full-test ranking.
- TEDM's complete values are visible with a dagger, while the text explicitly excludes them from the formal all-baseline denominator until null eligibility metadata are resolved.
- SimDiff is identified as reproduced point-only evidence and omitted only from the compact point table; it is not treated as a probability baseline.
- Deleted historical paper content was not restored or reused.

## Theory and evidence-boundary revision (2026-08-11)

### Mathematical verification

- Exact rational arithmetic on three positive second-moment cases confirms
  `R(a)-R(a*)=(nu^2+s^2)(a-a*)^2`.
- Gaussian precision algebra confirms that the posterior-mean coefficient is
  `nu^2/(nu^2+s^2)`.
- Boundary and representative numerical checks confirm
  `exp(-x) <= 1/(1+x)` for nonnegative `x`. The manuscript explicitly limits
  the resulting reliability ordering to the proxy equality and excludes
  `lambda*rho` from the bound.

### Configuration and claim verification

- Tracked ETTm1, Weather, ECL, and Traffic protocols match the disclosed
  `K=5`, `T=0.15`, 20 DDIM steps, reliability modes, and dataset-specific
  `lambda/tau` values.
- Source scans find no completed-result language for pending ablations,
  dependence scores, recalibration, repeated seeds, or efficiency profiles.
- Ten equation labels and all manuscript references are unique and resolved.
- The abstract remains approximately 150 words.
- Style checks report no banned transition, emphasis, subjective, bold-list,
  or planning-language patterns; LaTeX structure lines were manually excluded
  from the Markdown-oriented consecutive-line heuristic.

### Final build and visual verification

- Clean `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- Output: four US-Letter pages; final PDF SHA256
  `21a5ec28a14df08b817e3ac157f12921215fb96cccd2b5583d38e46e2f3898b6`.
- No overfull boxes, undefined citations, unresolved references, duplicate
  labels, missing assets, or fatal errors. One non-fatal page-3 Underfull vbox
  remains from float/column stretching; 180-dpi review shows no visible gap,
  clipping, overlap, or misalignment.
- All fonts are embedded and subsetted. Final 180-dpi renders of all four pages
  passed visual inspection; the Bayes and conservative-bound formulas remain
  readable at normal page width.
- The repository workspace checker could not run in this lightweight paper
  worktree because `.venv/bin/python` is absent. This did not affect the
  standalone LaTeX, algebra, source-trace, or PDF checks.
