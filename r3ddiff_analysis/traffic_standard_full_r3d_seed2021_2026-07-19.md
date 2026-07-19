# Traffic Full R3D Seed-2021 Validation-Only Training

## Result

**PASS.** The sole canonical seed-2021 run completed with status `exit_code=0`, reason `full_training_complete`, after a required atomic epoch-1 controlled stop and fresh-process resume. Validation early stopping selected epoch 7 at diffusion loss `0.7687210439`; the run stopped at epoch 12. This is validation-only candidate evidence, not a sampled, calibrated, tested, selected, or paper-level result.

## Frozen execution

- Run ID: `20260718T114028Z`
- Output: `r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260718T114028Z/`
- Git: `1fbe602053f575a756ecee866d34505a6926867f`
- Variant/train seed/cache seed: `full_r3d/2021/2021`
- Protocol SHA256: `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`
- Runner/trainer/cache-builder SHA256: `fddcc9fcce1ca65770d5fbed2bcab5463ec5b0cb82cb05822e20359fffbc8f9d` / `b983ea77fd6153e3e3e8c277da6518bfc8bad872a27b1a1e7873f30e28fe8c7a` / `7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6`
- Data SHA256 train/validation/setting: `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650` / `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2` / `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`

## Cache and recovery

The complete compact cache contains all `11,753` train and `1,565` validation queries in `92/13` shards. Its identity is `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`, apparent size is `61,717,768,853 B` (`57.47 GiB`), manifest SHA256 is `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`, and `test_loaded=0`.

Epoch 1 committed atomically, returned controlled code `75`, and preserved optimizer, history, patience, model, and RNG state. The runner then started a fresh trainer process with `--resume`; recovery verification passed, and the resumed history retained epoch 1 exactly.

## Training outcome

| Epoch | Train loss | Validation loss | Selection state |
| ---: | ---: | ---: | --- |
| 1 | 0.7690166093 | 0.7759242738 | improved |
| 2 | 0.7344701025 | 0.7709340585 | improved |
| 3 | 0.7290858432 | 0.7717532434 | no material improvement |
| 4 | 0.7272300946 | 0.7752430876 | no material improvement |
| 5 | 0.7255623760 | 0.7700945853 | improved |
| 6 | 0.7242587002 | 0.7688218759 | improved |
| 7 | 0.7237608454 | **0.7687210439** | **best** |
| 8 | 0.7226965608 | 0.7787359644 | patience 1 |
| 9 | 0.7213827413 | 0.7768201500 | patience 2 |
| 10 | 0.7216681869 | 0.7765678994 | patience 3 |
| 11 | 0.7205257253 | 0.7817363127 | patience 4 |
| 12 | 0.7200153679 | 0.7837608994 | patience 5 / stop |

The canonical best-model SHA256 is `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`. Best and last checkpoint file SHA256 values are `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` and `5799cf2fe1bdae52e46b8f6a1532dea43132ae45dfca20b4bbbb00287041e554`.

## Runtime and safety

The runner lasted about `63,920 s` (`17 h 45 m 20 s`), from `2026-07-18T11:40:27Z` through `2026-07-19T05:25:47Z`. The cache completed at `04:46:39Z`; training and final verification then completed without intervention.

Peak process-tree RSS was `69,024,620 KiB` (`65.83 GiB`). This exceeded the preflight estimate of `52--55 GiB`, so later planning must use the observed peak, but it remained well below the 200 GiB runtime gate. Minimum MemAvailable was `284,876,832 KiB` (`271.68 GiB`), and minimum disk free was `37,511,646,208 KiB`.

GPU 0--3 maximum temperatures were `54/51/53/51 C`, maximum sampled utilization was `13/4/4/3%`, and maximum used memory was `793/441/441/441 MiB`. Thermal slowdown remained `Not Active`; there was no CUDA error and no CPU fallback.

## Protocol disposition

All manifests and metrics retain `evidence_class=standard_benchmark_candidate_validation_only`, `test_loaded=0`, `test_access=forbidden`, and `paper_level_eligible=0`. Formal Traffic testing remains **NO-GO**. The next protocol step is Full R3D seed 2022 using the same immutable complete cache; it requires a new confirmation and may not be combined with seed 2023, No-Retrieval, validation sampling, calibration, or test work.
