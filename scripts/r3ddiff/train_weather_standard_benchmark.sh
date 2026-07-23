#!/usr/bin/env bash

set -euo pipefail

# Weather profile for the shared test-free compact/resumable standard runner.
# Frozen values are assigned, not defaulted, so caller environment drift fails
# to alter the dataset, archive identities, seed budget, or batch recipe.
export DATASET_NAME=Weather
export DATASET_SLUG=weather
export CHANNELS=21
export TRAIN_ROWS=36360
export VAL_ROWS=5079
export ALLOWED_TRAIN_SEEDS=2021
export LONG_CONFIRMATION_VAR=CONFIRM_LONG_WEATHER_TRAIN
export BENCHMARK_ROOT=r3ddiff_analysis/weather_standard_benchmark
export GUARD_SCHEMA=weather_standard_guard_v1
export MEMORY_ROOT=r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone
export PROTOCOL_FILE=r3ddiff_analysis/weather_standard_validation_protocol_v1.json
export EXPECTED_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e
export EXPECTED_SETTING_SHA256=3eac3b7d65e7aab91e61077bca81efd9ef8f08408cdd4d998766d016a162b524
export EXPECTED_TRAIN_SHA256=ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950
export EXPECTED_VAL_SHA256=2efe3984376ca45a3c187d9bdea9cc38f715396c10dc72066cef5d47d0b152e9

# The 21-channel Weather model can use a larger per-step batch than Traffic
# while preserving four-way DataParallel and the same validation-only recipe.
export PREFLIGHT_TRAIN_QUERIES=128
export PREFLIGHT_VAL_QUERIES=64
export PREFLIGHT_CACHE_SHARD_SIZE=64
export PREFLIGHT_BATCH_SIZE=64
export FULL_CACHE_SHARD_SIZE=512
export FULL_BATCH_SIZE=64
export MAX_TEMP_C=80
export EXPECTED_MAX_TEMP_C=80

exec bash scripts/r3ddiff/train_traffic_standard_benchmark.sh "$@"
