#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"

[ "$(sha256sum scripts/r3ddiff/sample_traffic_single_seed_validation.sh | awk '{print $1}')" = 2305af98adfcaca3800496bcb2fe3d8f041622dd0c15aeb3a4e3cad131a43623 ] || {
  echo "ERROR: shared validation runner SHA256 differs" >&2; exit 1;
}
[ "$(sha256sum tools/sample_r3ddiff_compact_validation.py | awk '{print $1}')" = 4c3a174afbee6a0153379754f277f3a22788823cc87d8981ad3c23b2a24c5e92 ] || {
  echo "ERROR: validation sampler SHA256 differs" >&2; exit 1;
}
[ "$(sha256sum tools/select_r3ddiff_single_seed_validation.py | awk '{print $1}')" = 612839e1dd5ad709bafef88b1844c210cc18f9cbf53894e677180ef4e2620ebb ] || {
  echo "ERROR: validation selector SHA256 differs" >&2; exit 1;
}

export PROFILE_NAME=Weather
export FULL_QUERIES=5079
export OUTPUT_ROOT=${OUTPUT_ROOT:-"r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/${RUN_ID:-RUN_ID_REQUIRED}"}
export CHECKPOINT=r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/trainer/best.pt
export CACHE_DIR=r3ddiff_analysis/weather_standard_benchmark/compact_cache_full_v1
export PROTOCOL=r3ddiff_analysis/weather_standard_validation_protocol_v1.json
export EXPECTED_CHECKPOINT_SHA256=017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f
export EXPECTED_MODEL_SHA256=f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2
export EXPECTED_CACHE_IDENTITY=582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf
export EXPECTED_CACHE_MANIFEST_SHA256=a97e0d2739531a2686ad29c281d481319351a2f188c4245126c56d782cdd8350
export EXPECTED_PROTOCOL_SHA256=415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e
export EVIDENCE_CLASS=single_seed_standard_benchmark_candidate_validation_only
export SELECTION_SCHEMA=weather_single_seed_validation_selection_v1
export PART_IO_MODE=${PART_IO_MODE:-optimized}
export MAX_WALL_SECONDS=${MAX_WALL_SECONDS:-21600}
export MAX_OUTPUT_GIB=${MAX_OUTPUT_GIB:-32}
export MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-64}
export MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-64}
export MAX_TEMP_C=${MAX_TEMP_C:-80}

exec bash scripts/r3ddiff/sample_traffic_single_seed_validation.sh
