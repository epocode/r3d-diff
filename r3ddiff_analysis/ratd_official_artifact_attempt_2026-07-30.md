# RATD Official Artifact Attempt - 2026-07-30

## Scope

The user asked to try the second recovery direction for faithful RATD
reproduction. This attempt checks whether official public artifacts or the
existing local official checkpoint can restore the TCN reference path under the
matched no-test protocol.

No long training, validation sampling, frozen-test sampling, test loader,
post-hoc calibration, download, large artifact relocation, or `paper/` work was
performed.

## Public Artifact Search

Public search found no usable official matched reference artifacts for the
R3D-Diff frozen protocol. The relevant public RATD repository evidence instead
confirms the missing-artifact problem:

- GitHub issue `stanliu96/RATD#1` reports `No module named
  'TCN.word_cnn'` when following the official retrieval command.
- GitHub issue `stanliu96/RATD#3` asks how to generate
  `./dataset/TCN/ele_idx_list.pt`.
- The public issue list still shows open reference-related issues, including
  missing reference files and reference-use questions.
- The official RATD README still says this is not the final code version.

Sources checked:

- `https://github.com/stanliu96/RATD/issues/1`
- `https://github.com/stanliu96/RATD/issues/3`
- `https://github.com/stanliu96/RATD/issues`
- `https://github.com/stanliu96/RATD`

## Local Checkpoint Compatibility Probe

The local checkpoint
`/root/coding/RATD/TCN-master/training/electricity__test1_20240421_163624/model.pt`
was inspected without modifying RATD source. A temporary import-compatible
class map was used only to unpickle the model on CPU and inspect its structure.

Verified structure:

- checkpoint pickle root class: `TCN.word_cnn.model.TCN`;
- required internal classes: `TCN.tcn.TemporalConvNet`,
  `TCN.tcn.TemporalBlock`, and `TCN.tcn.Chomp1d`;
- top-level modules: `encoder`, `tcn`, `decoder`, `drop`;
- `encoder` is `torch.nn.Linear`, not an embedding;
- `encoder.weight` shape is `(96, 96)`;
- `decoder.weight` shape is `(96, 400)`;
- TCN has four temporal blocks;
- first TCN block has `conv1.weight_v` shape `(400, 96, 2)`.

The only plausible encode route for the stock retrieval input
`(B, C, L) = (1, 321, 96)` is:

```text
encoder(x) -> transpose(1, 2) -> tcn(...)
```

This produces a finite vector tensor shaped `(1, 400, 321)` for a synthetic
electricity-shaped input.

## Matched-Protocol Implication

This checkpoint is tied to official retrieval length `L=96`. The R3D-Diff
frozen baseline protocol requires:

- `seq_len=336`;
- `pred_len=192`;
- `features=M`;
- train-only retrieval;
- validation-only checkpoint selection before any test access.

Because the checkpoint's learned `encoder` requires last dimension `96`, it
cannot directly encode matched `seq_len=336` history windows. Forcing it to
operate on 336-step histories would require either architecture surgery,
window slicing/pooling not specified by RATD, or retraining a new TCN encoder.
Any of those would be an adapter or new implementation, not faithful official
RATD reproduction.

The official config also records `H=168`, while the frozen protocol requires
`pred_len=192`. Therefore even the official electricity reference path is not
shape-compatible with the frozen protocol as-is.

## Conclusion

NO-GO for formal RATD matched retraining using the second recovery direction at
this time.

The local official checkpoint is useful evidence about the missing TCN class,
but it does not restore a faithful `seq_len=336`, `pred_len=192` reference
generator. Public official artifacts for the matched protocol were not found.

Formal RATD remains blocked until one of these happens:

1. the authors release the missing full official code/artifacts for the
   matched or adaptable protocol;
2. official reference indices/tensors for `336/192` are obtained and audited;
3. the project explicitly decides to label a reimplemented TCN reference
   generator as a non-official adapter baseline rather than faithful RATD.
