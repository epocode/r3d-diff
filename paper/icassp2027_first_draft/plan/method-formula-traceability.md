# Method Formula Traceability

| Manuscript relation | Status | Implementation evidence | Claim boundary |
| --- | --- | --- | --- |
| Eq. (residual-density), forecast-to-residual density translation | Exact change of variables for a fixed backbone | query residual is `query_y - query_mu`; forecast samples add `mu` | Does not assume an unbiased backbone or claim residuals are easier to learn |
| Eq. (retrieval-measure), weighted empirical measure and its mean | Exact identity for nonnegative softmax weights summing to one | `retrieval_condition_torch` and cosine top-k cache | The empirical measure is not claimed to consistently estimate the true conditional law |
| Eq. (reliability-statistics), weighted absolute disagreement and normalized KL selectivity | Exact definitions | `retrieval_condition_torch` in `tools/train_r3ddiff_standard.py` | Selectivity is not a correctness probability or variance guarantee |
| Eq. (oracle-shrinkage), risk-optimal scalar coefficient and excess risk | Exact under finite second moments and the displayed orthogonality assumption | Mathematical motivation only | The excess-risk square is exact for the scalar prototype, not a risk bound for the trained diffusion model |
| Eq. (bayes-shrinkage), Gaussian posterior mean | Exact under the displayed zero-mean Gaussian hierarchy | Mathematical motivation only | Estimating the hierarchy moments would produce an empirical-Bayes rule; the implementation does not estimate those moments and is not claimed to be that posterior |
| Eq. (implemented-shrinkage), exponential/selectivity reliability and prior | Exact implementation formula for adaptive and element-adaptive modes | `adaptive` and `element_adaptive` branches of `retrieval_condition_torch` | Under `u/tau=s^2/nu^2`, the reliability factor is no larger than the oracle coefficient; ordinal agreement alone gives only monotone motivation, and `lambda*rho` need not be below one |
| Eq. (condition-normalization), prior/disagreement conditioning | Exact tensor transformation | `prepare_training_batch` | Disagreement is scaled without centering and is not identified with predictive variance |
| Eq. (diffusion-objective), channel-mixed corruption and noise MSE | Exact training process plus the unrestricted population-risk identity | `channel_mixed_noise_like`, `q_sample`, and `diffusion_step_loss` | A finite Transformer is not claimed to attain the conditional-expectation optimum |
| Eq. (prior-initialization), uncertainty-scaled noised prior | Exact frozen sampler form | `ResidualDiffusion.sample` and compact validation/test samplers | Finite-step clipped DDIM is not claimed to sample the exact data distribution |
| Eq. (mean-preservation), prior-centering and ensemble mean | Exact finite-ensemble identity | compact samplers inverse-normalize, subtract sample mean, and add raw prior | Guarantees mean `mu+p`, not equality to the backbone or statistical non-regression |

## Evidence levels

The residual translation, empirical-measure moments, implementation equations, and finite-ensemble mean are exact. The scalar shrinkage optimum and excess-risk identity are exact only under the displayed second-moment model. The Gaussian posterior is exact only under its separate hierarchy. The exponential reliability rule is an implementation-faithful proxy: it has a conservative ordering under proxy equality, but carries no posterior, convergence, calibration, or generalization guarantee.
