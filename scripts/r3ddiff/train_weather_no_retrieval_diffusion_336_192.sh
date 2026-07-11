#!/usr/bin/env bash

set -euo pipefail

export MEMORY_DIR=${MEMORY_DIR:-"r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone"}
export OUTPUT_DIR=${OUTPUT_DIR:-"r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_no_retrieval"}
export EVAL_DIR=${EVAL_DIR:-"r3ddiff_analysis/weather_internal_eval_q512/no_retrieval_diffusion"}

bash scripts/r3ddiff/train_ettm1_no_retrieval_diffusion_336_192.sh
