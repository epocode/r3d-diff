# Submission Narrative Optimization Peer Review

## Stage 1: specification compliance

- Pass: the manuscript no longer frames the reported seed count as a
  limitation or requests additional training seeds; `seed 2021` remains only
  in the reproducibility protocol.
- Pass: the abstract, Introduction, Experiments, and Conclusion state the
  verified outcome directly: four first-place CRPS_SUM values, three
  second-place marginal CRPS values, and eight point improvements over the
  frozen PatchTST backbone.
- Pass: `Reliability-Constrained` and `risk-derived` were replaced by
  `Reliability-Aware` and `risk-motivated` in the title, text, subsection title,
  caption, and figure header.
- Pass: internal audit language such as `eligibility metadata`, `probability
  denominator`, `campaign`, `gate`, `sufficiently trained`, and `calibration is
  forbidden` is absent from the visible manuscript.
- Pass: SimDiff is no longer selectively omitted; RAFT, SimDiff, and SARAF all
  appear in the point table with traceable citations.
- Pass: Traffic remains `TBD`; no estimated or failed diagnostic value was
  promoted into the table.

## Stage 2: quality and claim review

- Pass: the out-of-fold diagnostic is explicitly separated from the final
  model memory, preventing leakage-safe diagnostic language from being read as
  a claim about every retrieval-memory construction.
- Pass: the scalar risk derivation remains exact under its stated assumptions,
  while the implemented disagreement/concentration rule is described as a
  motivated modulation rather than a calibrated posterior or universal bound.
- Pass: the manuscript attributes the observed result to the complete R3D-Diff
  system rather than claiming that the current evidence isolates disagreement
  or concentration as the causal component.
- Pass: the CRPS_SUM projection boundary appears once in the probability-result
  analysis and is not repeated as a weakness in the Abstract, Introduction, or
  Conclusion.
- Pass: no average-SOTA, full-joint-recovery, calibration-superiority, or
  statistical-significance claim was introduced.

## Remaining submission blockers

- Replace both RATD-A Traffic `TBD` cells with completed results.
- Replace the temporary RATD-A ECL values guarded by the source-only TODO.
- Fill author metadata and confirm the final ICASSP 2027 author kit.
- Direct disagreement/concentration ablation remains useful evidence, but the
  current manuscript does not pretend that this component attribution is
  already established.
