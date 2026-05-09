# IARD-Lite Scripts

These scripts run the first IARD-Lite ablation set:

- `fixed`: residual diffusion with fixed schedule and no gate
- `schedule`: residual diffusion with instance-adaptive schedule and no gate
- `full`: residual diffusion with instance-adaptive schedule and gate

By default, all IARD-Lite scripts use the D3U-style horizon:

- `seq_len=96`
- `pred_len=192`

Examples:

```bash
bash scripts/iard_long_term/IARDLite/Weather.sh
```

Run only the fastest smoke test:

```bash
IARD_VARIANTS="fixed" TRAIN_EPOCHS=5 bash scripts/iard_long_term/IARDLite/Weather.sh
```

Run the D3U-style schedule-only ETTm1 configuration:

```bash
IARD_VARIANTS="schedule" bash scripts/iard_long_term/IARDLite/ETTm1.sh
```

Override the default early-stopping budget:

```bash
TRAIN_EPOCHS=80 PATIENCE=10 bash scripts/iard_long_term/IARDLite/ETTm1.sh
```

For Traffic, keep `--iard_save_samples 0` unless you specifically need raw samples.
