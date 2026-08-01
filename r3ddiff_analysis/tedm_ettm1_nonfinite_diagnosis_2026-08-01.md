# TEDM ETTm1 Non-Finite Rollout Diagnosis

Date: `2026-08-01`

Campaign `20260801T055500Z` failed closed after `7070/11329` valid raw
validation parts. Query index `7070`, seed `12191`, was replayed only after
explicit user authorization. The replay used the frozen checkpoint and
validation input, wrote no part, changed no cache or checkpoint, and did not
access test.

The first non-finite operation occurs at rollout step `132`, track `26`,
channel `6`. All sampler-side inputs and statistics are finite immediately
before the denoiser. The preconditioner input at `[26,6,0]` is exactly zero.
The official TEDM noise schedule computes its data-dependent scale as
`mean / mean[..., :1]`; this gives `0/0` at that location. The resulting scale
NaN enters LinearNet and propagates across all `336` positions of that track
and channel. This directly explains the final `non-finite TEDM samples` guard.

The minimal defensible correction is an exact-zero denominator fallback: use
a neutral finite scale ratio for a track/channel only when its first
cumulative mean is exactly zero, then apply the already frozen scale bounds.
This is a numerical guard, not calibration, but it changes formal sampling
behavior. Skipping the query, changing its seed, retrying until a finite
outcome, or replacing NaNs post hoc are not acceptable.

The user explicitly confirmed this correction. The matched runner now labels
it `tedm_exact_zero_neutral_scale_v1`; the official source repository remains
unchanged. A CUDA no-write verification used the same frozen checkpoint and
100 tracks. Ordinary query `7069` was finite with zero guard hits. Failed
query `7070` was finite with two preconditioner guard hits and zero sampler
guard hits. No part or test artifact was written during verification. Campaign
resume must retain the original deadline rather than grant a fresh 96 hours.

Structured evidence:
`r3ddiff_analysis/tedm_ettm1_nonfinite_diagnosis_2026-08-01.json`.
