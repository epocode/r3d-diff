# Theory and Evidence-Boundary Peer Review

## Initial assessment

The revision materially improves the logical status of the shrinkage argument.
The oracle coefficient is now connected to an exact excess-risk identity and a
Gaussian posterior mean, while the implementation remains explicitly labeled
as a disagreement/concentration proxy. The empirical evidence is still
insufficient to attribute gains to each reliability component or to claim
recovery of the full joint distribution.

## Spec compliance review: PASS

- The Method contains the Gaussian Bayes/empirical-Bayes prototype, exact
  excess-risk identity, and conservative exponential ordering requested by the
  task packet.
- The conservative inequality is conditioned on
  `u/tau=s^2/nu^2`; ordinal proxy quality is not presented as a numerical
  bound, and the validation scale `lambda` is excluded from the guarantee.
- Frozen `K`, `T`, DDIM steps, reliability mode, `lambda`, and `tau` are
  disclosed without changing any reported experimental value.
- Abstract, Experiments, and Conclusion now restrict CRPS_SUM evidence to the
  channel-sum projection.
- Pending ablations, joint scores, calibration analysis, repeated seeds, and
  efficiency measurements appear only in planning files.

## Quality review: PASS WITH EXPERIMENTAL RISKS

- Mathematical claims are separated into exact identities, model-dependent
  posterior statements, proxy-equality bounds, and heuristic monotonicity.
- The prose follows the input-to-output Method flow and does not insert review
  instructions, mock values, or unsupported citations.
- The configuration disclosure exposes an important heterogeneity: ETTm1 uses
  global prior scaling, whereas Weather, ECL, and Traffic use element-adaptive
  reliability. The manuscript no longer leaves readers to assume one adaptive
  form generated all four rows.
- The four-page layout remains readable; all formulas, the overview figure,
  and Tables 1--4 fit without clipping.

## Remaining reviewer-facing risks

1. The empirical-Bayes discussion is an interpretation of the oracle
   prototype, not the implemented estimator. A reviewer can still ask why
   disagreement and concentration are good proxies.
2. No direct only-disagreement, only-concentration, query-versus-element, or
   no-adaptive-reliability result exists.
3. CRPS_SUM remains one projection; no Energy Score, Variogram Score, or
   covariance/correlation recovery evidence is available.
4. All main results use one training seed, and no matched Traffic overhead
   profile is reported.

These risks require the pending experiments in `plan/experiment-protocol.md`;
further wording alone cannot close them.
