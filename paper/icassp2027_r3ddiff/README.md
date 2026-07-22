# R3D-Diff ICASSP manuscript source

This directory is a multi-file LaTeX draft for ICASSP 2027. As of 2026-07-22, ICASSP 2027 has published its call for papers and the same 4+1-page limit, but has not published a new Paper Kit. The source therefore uses the latest complete official kit, ICASSP 2026:

- `spconf.sty` and `IEEEbib.bst` are unmodified files from the official ICASSP 2026 Paper Kit;
- `main.tex` is the Overleaf root file;
- `metadata.tex` contains title/authors/affiliations;
- `sections/`, `tables/`, and `figures/` contain the manuscript body, the active AI-generated architecture figure, and an editable TikZ backup;
- `tables/configurations.tex` is included in the manuscript, while `tables/evidence_status.tex` remains a non-compiled working table for later revisions;
- `references.bib` contains the current bibliography;
- `author_checklist.tex` is not compiled and records unresolved evidence/venue checks.

Official sources checked:

- ICASSP 2026 Paper Kit: https://cmsworkshops.com/ICASSP2026/papers/paper_kit.php
- ICASSP 2026 author guidelines: https://2026.ieeeicassp.org/author-guidelines/
- ICASSP 2027 call for papers: https://2027.ieeeicassp.org/wp-content/uploads/sites/13/2019/08/ICASSP2027-CallForPapers-July1.pdf

Upload this whole directory to Overleaf and set `main.tex` as the main document. The draft deliberately contains visible `TODO` markers for author metadata, funding, and final compliance wording.

Important: the current ICASSP policy requires authors to take full responsibility for manuscript content and places restrictions on LLM-generated text. The authors must independently verify and substantially revise this draft before submission, and retain an appropriate AI-assistance disclosure.
