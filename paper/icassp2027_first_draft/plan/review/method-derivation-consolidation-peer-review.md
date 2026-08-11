# Method Derivation Consolidation Review

## Overall assessment

The revised Method now presents a closed argument from the deterministic forecast to the scored probabilistic ensemble. Its strongest reviewer-facing feature is not equation count but evidence separation: exact identities, an assumption-dependent risk prototype, and the implemented heuristic are labeled as different claims.

## Stage 1: specification compliance

- **Result**: pass.
- The model-overview figure and training/inference distinction are preserved.
- Equations (1)--(9) cover residual-density translation, weighted empirical retrieval, evidence-quality statistics, the risk-optimal linear coefficient, implemented reliability, conditional normalization, diffusion training, noised-prior initialization, and finite-ensemble location control.
- The old full score identity and stepwise DDIM recurrence were intentionally omitted because they consume space without strengthening the reliability contribution.
- Query-adaptive, element-adaptive, and global variants match the implementation.
- Numeric leading zeros, tables, empirical claims, and evidence-eligibility boundaries are unchanged.

## Stage 2: quality and rigor

- **Result**: pass.
- The squared-risk optimum is derived under finite second moments and an explicit orthogonality assumption; positive curvature makes the displayed stationary point the unique minimizer.
- The manuscript does not equate residual disagreement with retrieval-noise variance. It presents the exponential rule as a first-order monotone proxy and states that validation selects `lambda` and `tau`.
- The text does not call similarity selectivity a correctness probability, the finite denoiser optimal, or the global-amplitude product a universal contraction.
- Prior-centering is disclosed as a frozen sampler operation. The exact identity guarantees ensemble mean `mu+p`, while empirical point non-regression remains an experimental result.
- The DDIM method is now cited to its primary ICLR paper.

## Remaining reviewer risks

- The mapping from weighted absolute disagreement to the risk ratio remains heuristic by design; the paper now states this boundary directly.
- The current compact experiment section does not isolate every reliability functional in a dedicated ablation. The theoretical argument therefore motivates the form but does not replace empirical comparison.
- The official ICASSP 2027 author kit still requires final revalidation when released.
