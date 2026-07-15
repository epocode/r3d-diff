#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DATASET=ETTm1 exec bash "${SCRIPT_DIR}/run_d3u_matched_336_192.sh" "$@"
