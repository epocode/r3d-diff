#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"

: "${CHECKPOINT:?CHECKPOINT is required}"
: "${EXPECTED_CHECKPOINT_SHA256:?EXPECTED_CHECKPOINT_SHA256 is required}"
: "${EXPECTED_MODEL_SHA256:?EXPECTED_MODEL_SHA256 is required}"

export PROFILE_NAME=Weather
export FULL_QUERIES=5079
export OUTPUT_ROOT=${OUTPUT_ROOT:-"r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}/validation"}
export CACHE_DIR=r3ddiff_analysis/weather_standard_benchmark/compact_cache_full_v1
export PROTOCOL=r3ddiff_analysis/weather_no_retrieval_end_to_end_protocol_v1.json
export EXPECTED_CACHE_IDENTITY=582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf
export EXPECTED_CACHE_MANIFEST_SHA256=a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350
export EXPECTED_PROTOCOL_SHA256=2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5
export EXPECTED_PRIOR_MODE=zero
export EXPECTED_SHRINK_ALPHA=0.0
export EXPECTED_JOINT_UNCERT_WEIGHT=0.0
export POWER_SPECS="1.0 power_1p0"
export SELECTOR_POWERS=1.0
export POWER_SELECTION_MODE=not_applicable
export EVIDENCE_CLASS=single_seed_standard_benchmark_no_retrieval_validation_only
export SELECTION_SCHEMA=weather_no_retrieval_validation_selection_v1
export PART_IO_MODE=${PART_IO_MODE:-optimized}
export MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-43200}
export MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-40}
export MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-64}
export MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-64}
export MAX_TEMP_C=${MAX_TEMP_C:-80}

exec bash scripts/r3ddiff/sample_traffic_single_seed_validation.sh
