# Verification Report

Verified on 2026-08-09 from repository evidence at `19527725bd2ca85eeeaefc678165eb32160a9237` and the restored-baseline merge record `d41c39210a6e5d1fe77634b1881dc55108427652`.

## Build and layout

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- PDF pages: 3; technical content and references remain within the ICASSP maximum.
- Log audit: no undefined citations/references, overfull boxes, underfull boxes, or warnings.
- Poppler rendering: all pages rendered and visually inspected at 180 dpi; no clipping, overlap, broken glyphs, table overflow, or floats placed after the conclusion.
- Font audit: all listed fonts are embedded and subsetted.
- Abstract: 146 words, within the latest public Paper Kit's approximate 100–150 word guidance.

## Numeric checks

Recomputed R3D-Diff relative CRPS_SUM reduction versus D3U from full-precision source rows:

| Dataset | Reduction |
| --- | ---: |
| ETTm1 | 4.9277% |
| Weather | 3.8907% |
| Electricity | 2.6896% |
| Traffic | 9.4145% |

Rounded manuscript claims (4.93%, 3.89%, 2.69%, 9.41%) match. Every point MSE/MAE pair is below its frozen PatchTST backbone; the 1% non-regression statement therefore passes without relying on rounding.

Added external rows were checked against tracked authoritative records:

- RATD-A full tests: ETTm1 `.6631/1.0927`, Weather `.3635/.6132` (CRPS/CRPS_SUM).
- RATD-A diagnostics: Electricity q128 `.3427/.2874`, Traffic q32 `11.5862/19.8099`.
- TEDM full campaigns: ETTm1 `.7628/.8184`, Weather `.6559/.3763`, Electricity `.7048/.7708`, Traffic `.6720/.8193`.

## Claim and boundary checks

- No “state of the art” or statistical-significance claim.
- Marginal CRPS losses versus D3U stated explicitly.
- PICP90 is reported as coverage with a nominal target, not minimized.
- RATD full ETTm1/Weather rows are labeled as an adapter reproduction; reduced-query ECL/Traffic rows are separated and excluded from full-test ranking.
- TEDM's complete values are visible with a dagger, while the text explicitly excludes them from the formal all-baseline denominator until null eligibility metadata are resolved.
- SimDiff is identified as reproduced point-only evidence and omitted only from the compact point table; it is not treated as a probability baseline.
- Deleted historical paper content was not restored or reused.
