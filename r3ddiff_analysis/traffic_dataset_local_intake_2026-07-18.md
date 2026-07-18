# Traffic Local Dataset Intake

Intake time: `2026-07-18`

## Outcome

The user-provided location `dataset/` is valid for the existing Traffic development dataset, but it contains **no fresh temporal extension**. It is therefore:

- **GO** as the already-seen input for explicitly diagnostic/development-only model work;
- **NO-GO** as the untouched validation/test source for a paper-level Traffic result.

No file was extracted, copied, rewritten, downloaded, or otherwise mutated.

## Dataset Tree

`dataset` is a repository symlink resolving to `/root/coding/dataset`.

The only directly stored Traffic data files are:

| Path | Size | Role |
| --- | ---: | --- |
| `dataset/traffic/traffic.csv` | `136,478,119 B` | existing Traffic CSV |
| `dataset/traffic/.DS_Store` | `6,148 B` | filesystem metadata, not data |

The tree also contains `dataset/all_datasets.zip`:

- size: `1,262,459,422 B`;
- SHA256: `3730ee9f111b7761c465d373cfe004756c365b28245c1c7942a590bd54a2bf7c`;
- Traffic members: directory, `.DS_Store`, and exactly one `all_datasets/traffic/traffic.csv`;
- archived Traffic member size: `136,478,119 B`;
- archived Traffic member SHA256: `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.

The archived member is byte-identical to `dataset/traffic/traffic.csv`; it is a packaged duplicate, not a second dataset or later time period.

## CSV Identity and Coverage

`dataset/traffic/traffic.csv`:

- SHA256: `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`;
- raw header-line SHA256, including its terminating CRLF: `835da6ab3dfedf2c8e898eef36012e0f5efecbfa8d2a66753ffc4d0b86787cab`;
- columns: 863 total (`date` plus 862 sensors);
- value-column order: `0..860, OT`;
- rows: 17,544;
- first timestamp: `2016-07-01 02:00:00`;
- last timestamp: `2018-07-02 01:00:00`;
- duplicate timestamps: 0;
- non-hourly intervals: 0;
- malformed-width rows, empty numeric cells, or nonnumeric value cells: 0;
- sensor-unit metadata: absent from the CSV, so units cannot be independently verified from this file alone.

This exactly matches the source already used to create the current train/validation/test splits, PatchTST residual memory, R3D diagnostics, and complete D3U test result. Its current test interval is already exposed.

## Search Boundary

Read-only recursive inspection covered:

- Traffic filename variants under `dataset/`;
- hidden files under `dataset/traffic/`;
- local ZIP/GZIP/BZIP2/XZ/Parquet/NPZ candidates visible within four levels;
- all ZIP member names containing `traffic`, without extracting them;
- all 30 disk CSV headers and all 30 CSV members in the ZIP for the 862-series Traffic schema.

No other Traffic CSV, shard, Parquet file, compressed extension, or later timestamp range was found.

`PEMS-SF_TRAIN.ts` and `PEMS-SF_TEST.ts` were also checked as a possible transportation-data ambiguity. They are a different 963-dimensional daily classification dataset with 144 ten-minute values per day and no compatible timestamps; they cannot extend this 862-sensor hourly series.

## Commands and Negative Finding

Primary checks:

```bash
readlink -f dataset
ls -la dataset dataset/traffic
find -L dataset -maxdepth 4 -type f ...
sha256sum dataset/traffic/*
```

The host has no `unzip` binary, so the attempted read-only `unzip -Z1`/`unzip -l` listing returned `command not found`. Python's standard-library `zipfile` was then used to list members and stream the Traffic member through SHA256; no extraction or output file was created.

A separate read-only Python probe used only the CSV header and `date` column to verify column count, sensor count, row count, first/last timestamp, duplicates, and hourly continuity. It also streamed the complete ZIP itself for identity recording.

## Protocol Consequence

Pointing to the existing project dataset resolves where the development data lives, but does not resolve the untouched-data blocker. Two defensible routes remain:

1. Name/authorize a genuine subsequent source for the same 862 sensors, then acquire and seal the selected 5,264-hour fresh-validation plus fresh-test extension in a separate stage.
2. Use the current CSV only for diagnostic trainer hardening and model development, while explicitly excluding Traffic from paper-level formal comparison under this split.

The current file cannot be relabeled, resplit, or unpacked from the ZIP to manufacture fresh evidence.
