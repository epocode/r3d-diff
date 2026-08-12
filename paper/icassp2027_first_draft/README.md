# R3D-Diff ICASSP 2027 First Draft

This directory is a new paper draft built from the current repository evidence. It does not restore or reuse the deleted historical manuscript.

## Build

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The generated PDF is `main.pdf`; the stable deliverable is `output/pdf/r3d-diff-icassp2027-first-draft.pdf`.

## Template status

As checked on 2026-08-09, the [ICASSP 2027 publishing page](https://2027.ieeeicassp.org/publishing-and-paper-presentation-options/) permits four pages of technical content, including figures and tables, plus an optional fifth page containing references only. The linked submission/template route did not expose a distinct downloadable 2027 author kit. This draft therefore uses the official `spconf.sty` from the latest publicly available [ICASSP 2026 Paper Kit](https://cmsworkshops.com/ICASSP2026/papers/paper_kit.php), with the installed `ieeetr` BibTeX style as a provisional bibliography fallback. Before submission, replace or confirm both files against the released ICASSP 2027 kit, then rerun the page-boundary audit.

The current page count is verified after each revision; see `plan/verification-report.md` for the latest build result.

## Evidence boundary

- The probability table displays raw-100 results for D3U, NsDiff, R3D-Diff, four TEDM campaigns, and the available RATD adapter values on ETTm1, Weather, and ECL.
- TEDM is dagger-marked because the ECL/Traffic configurations are protocol-aligned extensions beyond the original report.
- RATD is labeled as an adapter reproduction. The working PDF temporarily displays the available ECL values without a coverage marker; the source-level submission blocker requires replacing them after the complete evaluation. Both Traffic cells remain explicit `TBD` placeholders pending a completed full run.
- RAFT, SimDiff, and SARAF are included as matched point-only baselines in the point table.
