#!/usr/bin/env bash
set -euo pipefail

# Lightweight audit runner for the first OOF/cross-fitting residual-bank check.
# This script does not train a backbone and does not create residual memory.
# It only compares an existing in-sample bank with an existing OOF bank.

PYTHON=${PYTHON:-.venv/bin/python}

INSAMPLE_MEMORY_DIR=${INSAMPLE_MEMORY_DIR:-r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone}
OOF_MEMORY_DIR=${OOF_MEMORY_DIR:-}

MAX_QUERIES=${MAX_QUERIES:-512}
TOP_K=${TOP_K:-5}
CHUNK_SIZE=${CHUNK_SIZE:-128}
SEED=${SEED:-2021}

OUTPUT_JSON=${OUTPUT_JSON:-r3ddiff_analysis/residual_bank_risk_ettm1_336_192_oof_compare.json}
OUTPUT_MD=${OUTPUT_MD:-r3ddiff_analysis/residual_bank_risk_ettm1_336_192_oof_compare.md}

if [ -z "${OOF_MEMORY_DIR}" ]; then
  cat <<'EOF'
OOF_MEMORY_DIR is required.

This runner intentionally does not train fold backbones. To complete the OOF
audit, first create a residual memory directory with the same files as the
in-sample bank:

  train.npz
  val.npz
  test.npz
  setting.txt

The train.npz residuals must be out-of-fold/cross-fit residuals: every train
window's mu/residual must be produced by a backbone that did not train on that
window. Val/test can use the final full-train backbone or an explicitly
declared OOF-compatible evaluation backbone, but the protocol must state which.

After that, run for example:

  OOF_MEMORY_DIR=r3ddiff_memory/<oof-bank-dir> \
  bash scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh

Do not start the fold-backbone training without explicit user confirmation.
EOF
  exit 2
fi

for path in "${INSAMPLE_MEMORY_DIR}" "${OOF_MEMORY_DIR}"; do
  for split in train val test; do
    if [ ! -f "${path}/${split}.npz" ]; then
      echo "missing ${path}/${split}.npz" >&2
      exit 1
    fi
  done
done

"${PYTHON}" tools/audit_residual_bank_risk.py \
  --candidate "insample=${INSAMPLE_MEMORY_DIR}" \
  --candidate "oof=${OOF_MEMORY_DIR}" \
  --query_memory_dir "${INSAMPLE_MEMORY_DIR}" \
  --query_splits val,test \
  --max_queries "${MAX_QUERIES}" \
  --top_k "${TOP_K}" \
  --chunk_size "${CHUNK_SIZE}" \
  --seed "${SEED}" \
  --output_json "${OUTPUT_JSON}" \
  --output_md "${OUTPUT_MD}"

echo "wrote ${OUTPUT_JSON}"
echo "wrote ${OUTPUT_MD}"
