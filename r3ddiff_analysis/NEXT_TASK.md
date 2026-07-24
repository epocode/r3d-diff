# Next Task: Rebuild and verify the updated manuscript PDF

## Objective

Rebuild `paper/icassp2027_r3ddiff/build/main.pdf` after the completed Traffic
No-Retrieval row and narrative update, then verify page count, references,
citations, layout warnings, size, and SHA256.

## Current blocker

The current environment no longer exposes `latexmk`, `pdflatex`, or `bibtex`
on PATH, although the earlier pre-Traffic PDF remains present. Do not treat
that stale PDF as containing the new Traffic No-Retrieval result.

## Required execution

1. Use the existing TeX toolchain if it becomes available; do not silently
   install packages or use an unapproved remote compiler.
2. Run the frozen local build:
   `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
   -outdir=build main.tex`.
3. Require no fatal error, undefined citation/reference, or overfull box.
4. Record the new PDF page count, byte size, SHA256, and any underfull
   warnings.
5. Update `CURRENT_STATE.md`, set the next single objective to the matched
   NsDiff feasibility/protocol package, append `experiment_log.md`, and
   commit the build handoff.

## Explicit boundary

No baseline download, training, sampling, test access, package installation,
remote compilation, or large artifact relocation is authorized.
