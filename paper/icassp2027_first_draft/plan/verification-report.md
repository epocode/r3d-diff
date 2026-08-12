# Verification Report

Verified on 2026-08-11 from paper-branch base `dc2a2d4`, repository evidence at `19527725bd2ca85eeeaefc678165eb32160a9237`, and the restored-baseline merge record `d41c39210a6e5d1fe77634b1881dc55108427652`.

## Build and layout

- Clean `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- PDF pages: 4 on US Letter; technical content remains within the four-page limit, with the concluding discussion, declarations, and references sharing page 4.
- Log audit: no undefined citations/references, overfull or underfull boxes, warnings, fatal errors, or missing assets.
- Model overview: slide-2 render appears at the top of page 2 across both columns; effective resolution is 260 ppi. Caption, training-only paths, and section reference are visible without clipping.
- Poppler rendering: all pages rendered and visually inspected at 180 dpi; no clipping, overlap, broken glyphs, table overflow, or floats placed after the conclusion.
- Font audit: all listed manuscript fonts are embedded and subsetted.
- Stable PDF SHA256 after the latest RATD/rank-format revision: `c44c6d0420fab10d414d86e0773eecac83911ad68c2f65cd0d757be29f168d9b`.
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

- RATD-A displayed values: ETTm1 `0.6631/1.0927`, Weather `0.3635/0.6132`, and Electricity q128 `0.3427/0.2874` (CRPS/CRPS_SUM). Traffic is `TBD`; its old q32 failure values are not manuscript results.
- TEDM full campaigns: ETTm1 `0.7628/0.8184`, Weather `0.6559/0.3763`, Electricity `0.7048/0.7708`, Traffic `0.6720/0.8193`.

## Claim and boundary checks

- No “state of the art” or statistical-significance claim.
- Marginal CRPS losses versus D3U stated explicitly.
- PICP90 is reported as coverage with a nominal target, not minimized.
- RATD is labeled as an adapter reproduction. At the user's direction, the working PDF displays the temporary ECL values without a coverage note; a source-only submission blocker requires replacement after full-test evaluation. Traffic uses two `TBD` placeholders and is excluded until completed.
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

## RATD result completion (2026-08-11)

- Source-value scan confirms RATD-A ETTm1 `0.6631/1.0927`, Weather
  `0.3635/0.6132`, and ECL `0.3427/0.2874`; Traffic contains exactly two
  displayed `TBD` cells.
- A filtered table diff is empty after removing the caption and RATD rows,
  confirming that every non-RATD probability value and emphasis marker is
  unchanged.
- Manuscript-source and PDF-text scans contain neither `11.5862` nor
  `19.8099`, and contain no reference to the retired RATD diagnostic table.
- Clean `latexmk` compilation passes with no warnings, unresolved citations,
  unresolved references, overfull boxes, or underfull boxes. The PDF remains
  four US-Letter pages, and every font is embedded and subsetted.
- Rank verification confirms that bold marks D3U marginal CRPS and R3D-Diff
  CRPS_SUM on all four datasets. Underline marks R3D-Diff marginal CRPS on
  ETTm1, Weather, and Traffic; NsDiff marginal CRPS on ECL; and D3U CRPS_SUM
  on all four datasets.
- All four pages were rendered with Poppler at 180 dpi and visually inspected.
  The ECL values, rank underlines, and both Traffic placeholders are legible
  and aligned; no clipping, overlap, broken glyph, or float-order defect
  appears.
- User-directed temporary presentation check: PDF text contains no `q128`,
  `128-query`, or ECL coverage disclosure. The source-only TODO remains above
  the ECL RATD-A row and records that `0.3427/0.2874` must be replaced by the
  completed full-test raw-100 values before submission.
- Final PDF SHA256: `f9308941e276999c56d4e901bbe0fe3bfadd62d9bae3ee6f5e325dea77c0fed1`.

## Submission narrative optimization (2026-08-11)

- Clean `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` after
  `latexmk -C`: pass. The final log contains no warnings, undefined citations,
  unresolved references, overfull/underfull boxes, or fatal errors.
- Output remains four US-Letter pages. Every listed font is embedded and
  subsetted. The stable PDF exactly matches `main.pdf`; SHA256 is
  `44b396b1d91c1a9f4133e686279811c1ce568974a33b1c178a3c630c46e05965`.
- PDF-text scans find none of the rejected manuscript terms: single-/multi-seed
  limitation language, `Reliability-Constrained`, `risk-derived`, 1% gate,
  eligibility metadata, probability denominator, campaign, `calibration is
  forbidden`, or the repeated absolute marginal-CRPS weakness statement.
  `seed 2021` remains only in the protocol.
- The probability table contains exactly eight bold and eight underlined values;
  the point table also contains exactly eight bold and eight underlined values.
  Their first/second-place assignments were checked against unrounded records.
- The SimDiff rows match the tracked full-test values for ETTm1, Weather, ECL,
  and Traffic. BibTeX compilation resolves both new SimDiff and SARAF citations.
- The figure remains 1822 by 863 pixels. Its stage-2 heading now reads
  `Reliability-Aware Retrieval`; SHA256 is
  `2e864c498a91b3776420c78c9c5824678975c7f37e1cf78b879c07e22eda1de8`.
- Poppler renders at 180 dpi show no clipping, overlap, broken glyph, table
  overflow, or float-order defect. The revised figure heading, long probability
  caption, complete five-method point table, Conclusion, and added references
  remain legible.
- `git diff --check -- paper/icassp2027_first_draft` passes. The repository
  workspace checker remains unavailable in this lightweight worktree because
  `.venv/bin/python` is absent; no artifact-dependent operation was required.
