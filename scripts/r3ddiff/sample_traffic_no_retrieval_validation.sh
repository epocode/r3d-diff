#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"

: "${CHECKPOINT:?CHECKPOINT is required}"
: "${EXPECTED_CHECKPOINT_SHA256:?EXPECTED_CHECKPOINT_SHA256 is required}"
: "${EXPECTED_MODEL_SHA256:?EXPECTED_MODEL_SHA256 is required}"

export PROFILE_NAME=Traffic
export FULL_QUERIES=1565
export OUTPUT_ROOT=${OUTPUT_ROOT:-"r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}/validation"}
export CACHE_DIR=r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1
export PROTOCOL=r3ddiff_analysis/traffic_no_retrieval_end_to_end_protocol_v1.json
export EXPECTED_CACHE_IDENTITY=6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43
export EXPECTED_CACHE_MANIFEST_SHA256=cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73
export EXPECTED_PROTOCOL_SHA256=532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d
export EXPECTED_PRIOR_MODE=zero
export EXPECTED_SHRINK_ALPHA=0.0
export EXPECTED_JOINT_UNCERT_WEIGHT=0.0
export POWER_SPECS="1.0 power_1p0"
export SELECTOR_POWERS=1.0
export POWER_SELECTION_MODE=not_applicable
export EVIDENCE_CLASS=single_seed_protocol_matched_standard_validation_only
export SELECTION_SCHEMA=traffic_no_retrieval_validation_selection_v1
export PART_IO_MODE=${PART_IO_MODE:-optimized}
export MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-172800}
export MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-400}
export MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-64}
export MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-64}
# The frozen Traffic protocol has no numeric temperature ceiling. The generic
# runner still records temperature and always fails closed on NVML thermal
# slowdown; this sentinel only disables its legacy numeric comparison.
export MAX_TEMP_C=${MAX_TEMP_C:-2147483647}

exec bash scripts/r3ddiff/sample_traffic_single_seed_validation.sh
