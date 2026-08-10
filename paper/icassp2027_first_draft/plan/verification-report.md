# Verification Report

Verified on 2026-08-09 from repository head `19527725bd2ca85eeeaefc678165eb32160a9237`.

## Build and layout

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: pass.
- PDF pages: 3; technical content and references remain within the ICASSP maximum.
- Log audit: no undefined citations/references, overfull boxes, underfull boxes, or warnings.
- Poppler rendering: all pages rendered and visually inspected at 140 dpi; no clipping, overlap, broken glyphs, or table overflow.
- Font audit: all listed fonts are embedded and subsetted.
- Abstract: 144 words, within the latest public Paper Kit's approximate 100–150 word guidance.

## Numeric checks

Recomputed R3D-Diff relative CRPS_SUM reduction versus D3U from full-precision source rows:

| Dataset | Reduction |
| --- | ---: |
| ETTm1 | 4.9277% |
| Weather | 3.8907% |
| Electricity | 2.6896% |
| Traffic | 9.4145% |

Rounded manuscript claims (4.93%, 3.89%, 2.69%, 9.41%) match. Every point MSE/MAE pair is below its frozen PatchTST backbone; the 1% non-regression statement therefore passes without relying on rounding.

## Claim and boundary checks

- No “state of the art” or statistical-significance claim.
- Marginal CRPS losses versus D3U stated explicitly.
- PICP90 is reported as coverage with a nominal target, not minimized.
- RATD reduced-query and TEDM unresolved-eligibility outputs are not in the formal probability table.
- SimDiff omission is attributed to missing tracked frozen summary, not performance.
- Deleted historical paper content was not restored or reused.
