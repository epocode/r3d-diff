# Capability Audit

| Capability | Status | Evidence |
| --- | --- | --- |
| Story and scope freeze | Pass | `project-overview.md`, `outline.md` |
| Literature grounding | Pass with provisional bibliography style | Nine cited sources; official ICASSP bibliography file must be swapped in when the 2027 kit appears |
| Method/code alignment | Pass | Retrieval, reliability, normalization, DDPM, and sampling match frozen code behavior |
| Experiment protocol | Pass | `experiment-protocol.md`; 336/192/M, seed 2021, raw-100, train-only state |
| Evidence eligibility | Pass | TEDM is visibly dagger-marked; RATD is labeled as an adapter; reduced-query RATD rows are isolated from full-test ranking |
| Negative-result reporting | Pass | Marginal CRPS disadvantage and uneven PICP90 stated in abstract, experiments, and conclusion |
| Numerical traceability | Pass | `evidence-map.md`; source rows checked against tracked repository artifacts |
| PDF layout | Pass | Latest public ICASSP 2026 `spconf.sty`; three A4 pages; zero compiler warnings; 8pt table text; fonts embedded |
| ICASSP 2027 final-template compliance | Pending | The public 2027 author kit is not yet exposed; see `TEMPLATE_STATUS.md` |
| Submission metadata | Pending authors | Author/affiliation/email, funding, and conflicts remain explicit placeholders |
