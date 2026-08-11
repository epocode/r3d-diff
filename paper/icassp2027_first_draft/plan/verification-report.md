# Verification Report

Verified on 2026-08-11 from paper-branch base `81fc9b8`, repository evidence at `19527725bd2ca85eeeaefc678165eb32160a9237`, and the restored-baseline merge record `d41c39210a6e5d1fe77634b1881dc55108427652`.

## Build and layout

- Clean `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- PDF pages: 4 on US Letter; technical content ends on page 3 and page 4 contains references only.
- Log audit: no undefined citations/references, overfull boxes, fatal errors, or missing assets. Two underfull-vbox notices arise at float/column page breaks; the affected pages pass visual inspection.
- Model overview: slide-2 render appears at the top of page 2 across both columns; effective resolution is 260 ppi. Caption, training-only paths, and section reference are visible without clipping.
- Poppler rendering: all pages rendered and visually inspected at 180 dpi; no clipping, overlap, broken glyphs, table overflow, or floats placed after the conclusion.
- Font audit: all listed manuscript fonts are embedded and subsetted.
- Stable PDF SHA256: `d3d75b5ecd732d5db472afd673bb4892594869c9f827ee37685d2e8a4a696eb9`.
- Abstract: 146 words, within the latest public Paper Kit's approximate 100–150 word guidance.

## Method overview checks

- The new subsection follows the required input-to-output flow and introduces no architecture dimensions or empirical claims.
- The target future appears only in training-only residual construction; inference is stated to use the current history and fixed training memory.
- The prose distinguishes the retrieved prior from the generated residual ensemble and states the final sample composition explicitly.
- The existing malformed `,quad` in the forward-diffusion equation was corrected to `\qquad`.
- The method section contains approximately 452 prose words after LaTeX conversion; the added overview is two connected paragraphs rather than a module list.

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
