#!/usr/bin/env bash

set -euo pipefail
umask 077

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${REPO_ROOT}"

CONFIRM_LONG_EVAL=${CONFIRM_LONG_EVAL:-0}
ACK_TRAFFIC_PROTOCOL_LIMITATION=${ACK_TRAFFIC_PROTOCOL_LIMITATION:-0}
RUN_ID=${RUN_ID:-}
PYTHON=${PYTHON:-.venv/bin/python}
PHYSICAL_GPUS=${PHYSICAL_GPUS:-0,1,2,3}
DATA_PARALLEL_DEVICES=${DATA_PARALLEL_DEVICES:-0,1,2,3}
MAX_TEMP_C=${MAX_TEMP_C:-83}
MAX_START_TEMP_C=${MAX_START_TEMP_C:-45}
MIN_FREE_MIB=${MIN_FREE_MIB:-2048}
MIN_START_FREE_MIB=${MIN_START_FREE_MIB:-8192}
MAX_START_UTIL_PCT=${MAX_START_UTIL_PCT:-5}
MAX_START_USED_MIB=${MAX_START_USED_MIB:-256}
MIN_HOST_AVAILABLE_GIB=${MIN_HOST_AVAILABLE_GIB:-200}
MIN_DISK_FREE_GIB=${MIN_DISK_FREE_GIB:-768}
MONITOR_INTERVAL=${MONITOR_INTERVAL:-5}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-4}
QUERY_CHUNK_SIZE=${QUERY_CHUNK_SIZE:-4}
SAMPLE_CHUNK_SIZE=${SAMPLE_CHUNK_SIZE:-100}

CHECKPOINT=r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt
CHECKPOINT_METRICS=r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/metrics.json
CHECKPOINT_SHA256=6b5fe7d48c6e98c2d235b81effd29d2d97596d8d22d6fb86799c01a8113d706c
MEMORY_ROOT=r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone
TRAIN_ARCHIVE_SIZE=33438091819
TRAIN_ARCHIVE_IDENTITY=45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f
VAL_ARCHIVE_SIZE=4461708479
VAL_ARCHIVE_IDENTITY=68b805884d4a32d500a6c25bdea8c8c2dc706edbd05097defd506d0198859ba8
TEST_ARCHIVE_SIZE=9444728787
TEST_ARCHIVE_IDENTITY=534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe
MEMORY_SETTING_SIZE=1163
MEMORY_SETTING_SHA256=f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269
OUTPUT_DIR=r3ddiff_analysis/development_eval_192_full/Traffic_336_192_power2_complete_test
PART_CACHE_DIR=${OUTPUT_DIR}/sample_part_cache
MANIFEST=${OUTPUT_DIR}/run_manifest.txt
SELECTION_FILE=${OUTPUT_DIR}/validation_selection.json
COMPLETION_MARKER=${OUTPUT_DIR}/COMPLETE
RAW_OUTPUT_DIR=${OUTPUT_DIR}/raw_scale_1
SUM_SCALES="0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0"
RESIDUAL_SCALES="0.25 0.5 0.75 1.0 1.25 1.5 2.0"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

if [ ! -x "${PYTHON}" ]; then
  die "Python executable is missing: ${PYTHON}"
fi
for required_path in   "${CHECKPOINT}"   "${CHECKPOINT_METRICS}"   "${MEMORY_ROOT}/setting.txt"   "${MEMORY_ROOT}/train.npz"   "${MEMORY_ROOT}/val.npz"   "${MEMORY_ROOT}/test.npz"; do
  [ -f "${required_path}" ] || die "required artifact is missing: ${required_path}"
done

actual_checkpoint_sha=$(sha256sum "${CHECKPOINT}" | awk '{print $1}')
[ "${actual_checkpoint_sha}" = "${CHECKPOINT_SHA256}" ] || die "checkpoint SHA256 mismatch"

"${PYTHON}" - "${CHECKPOINT_METRICS}" "${MEMORY_ROOT}" <<'PY'
import hashlib
import json
import pathlib
import sys
import zipfile

import numpy.lib.format as fmt

metrics_path = pathlib.Path(sys.argv[1])
memory_root = pathlib.Path(sys.argv[2])
metrics = json.loads(metrics_path.read_text())
if metrics.get("memory_dir") != str(memory_root):
    raise SystemExit("checkpoint metrics memory_dir mismatch")
if float(metrics.get("common_head_scale", -1)) != 0.5:
    raise SystemExit("checkpoint common_head_scale mismatch")
expected = {
    "train": {
        "x": ((11753, 336, 862), "float32"),
        "y": ((11753, 192, 862), "float32"),
        "mu": ((11753, 192, 862), "float32"),
        "residual": ((11753, 192, 862), "float32"),
    },
    "val": {
        "x": ((1565, 336, 862), "float32"),
        "y": ((1565, 192, 862), "float32"),
        "mu": ((1565, 192, 862), "float32"),
        "residual": ((1565, 192, 862), "float32"),
    },
    "test": {
        "x": ((3317, 336, 862), "float32"),
        "y": ((3317, 192, 862), "float32"),
        "mu": ((3317, 192, 862), "float32"),
        "residual": ((3317, 192, 862), "float32"),
    },
}
expected_archives = {
    "train": (33438091819, "45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f"),
    "val": (4461708479, "68b805884d4a32d500a6c25bdea8c8c2dc706edbd05097defd506d0198859ba8"),
    "test": (9444728787, "534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe"),
}
for split, members in expected.items():
    archive_path = memory_root / (split + ".npz")
    expected_size, expected_identity = expected_archives[split]
    if archive_path.stat().st_size != expected_size:
        raise SystemExit("{} archive size mismatch".format(split))
    with zipfile.ZipFile(archive_path) as archive:
        entries = [
            (item.filename, int(item.CRC), int(item.file_size), int(item.compress_size))
            for item in archive.infolist()
        ]
        value = {"entries": entries, "size": archive_path.stat().st_size}
        actual_identity = hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if actual_identity != expected_identity:
            raise SystemExit("{} archive identity mismatch".format(split))
        for key, (expected_shape, expected_dtype) in members.items():
            with archive.open(key + ".npy") as handle:
                version = fmt.read_magic(handle)
                shape, _fortran, dtype = fmt._read_array_header(handle, version)
            if tuple(shape) != expected_shape or str(dtype) != expected_dtype:
                raise SystemExit(
                    "{} {} header mismatch: shape={} dtype={}".format(split, key, shape, dtype)
                )
setting_path = memory_root / "setting.txt"
if setting_path.stat().st_size != 1163:
    raise SystemExit("memory setting size mismatch")
if hashlib.sha256(setting_path.read_bytes()).hexdigest() != "f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269":
    raise SystemExit("memory setting SHA256 mismatch")
print("Traffic checkpoint/memory identity and header audit passed")
PY

echo "Traffic-336-192 R3D complete-test runner"
echo "evidence_class=development_seen_complete_test"
echo "paper_level_eligible=0"
echo "protocol_limitation=power2/noise recipe was selected after Traffic test-guided development"
echo "checkpoint=${CHECKPOINT}"
echo "checkpoint_sha256=${CHECKPOINT_SHA256}"
echo "memory=${MEMORY_ROOT}"
echo "val/test rows=1565/3317; samples=100; steps=20; channels=862"
echo "parts val/test=392/830; query/sample chunk=${QUERY_CHUNK_SIZE}/${SAMPLE_CHUNK_SIZE}"
echo "estimated cache about 593 GiB; require at least ${MIN_DISK_FREE_GIB} GiB free"
echo "estimated runtime 34--42 h; reserve 48 h"
echo "output=${OUTPUT_DIR}"

if [ "${CONFIRM_LONG_EVAL}" != "1" ]; then
  echo "Dry run only. No output directory was created."
  echo "A launch additionally requires ACK_TRAFFIC_PROTOCOL_LIMITATION=1."
  exit 0
fi
if [ "${ACK_TRAFFIC_PROTOCOL_LIMITATION}" != "1" ]; then
  die "paper-level protocol is NO-GO; set ACK_TRAFFIC_PROTOCOL_LIMITATION=1 only for development-seen complete-test evidence"
fi
case "${RUN_ID}" in
  20[0-9][0-9][01][0-9][0-3][0-9]T[0-2][0-9][0-5][0-9][0-5][0-9]Z) ;;
  *) die "RUN_ID must have UTC form YYYYMMDDTHHMMSSZ" ;;
esac
[ "${PHYSICAL_GPUS}" = "0,1,2,3" ] || die "PHYSICAL_GPUS is frozen to 0,1,2,3"
[ "${DATA_PARALLEL_DEVICES}" = "0,1,2,3" ] || die "DATA_PARALLEL_DEVICES is frozen to 0,1,2,3"
[ "${EVAL_BATCH_SIZE}" = "4" ] || die "EVAL_BATCH_SIZE is frozen to 4"
[ "${QUERY_CHUNK_SIZE}" = "4" ] || die "QUERY_CHUNK_SIZE is frozen to 4"
[ "${SAMPLE_CHUNK_SIZE}" = "100" ] || die "SAMPLE_CHUNK_SIZE is frozen to 100"
[ "${MAX_TEMP_C}" = "83" ] || die "MAX_TEMP_C is frozen to 83"
[ "${MAX_START_TEMP_C}" = "45" ] || die "MAX_START_TEMP_C is frozen to 45"
[ "${MIN_FREE_MIB}" = "2048" ] || die "MIN_FREE_MIB is frozen to 2048"
[ "${MIN_START_FREE_MIB}" = "8192" ] || die "MIN_START_FREE_MIB is frozen to 8192"
[ "${MAX_START_UTIL_PCT}" = "5" ] || die "MAX_START_UTIL_PCT is frozen to 5"
[ "${MAX_START_USED_MIB}" = "256" ] || die "MAX_START_USED_MIB is frozen to 256"
[ "${MIN_HOST_AVAILABLE_GIB}" = "200" ] || die "MIN_HOST_AVAILABLE_GIB is frozen to 200"
[ "${MIN_DISK_FREE_GIB}" = "768" ] || die "MIN_DISK_FREE_GIB is frozen to 768"
[ "${MONITOR_INTERVAL}" = "5" ] || die "MONITOR_INTERVAL is frozen to 5"

rg -q -- "--strict_part_cache" tools/calibrate_r3ddiff_all.py || die "generator lacks --strict_part_cache"
rg -q -- "--indexed_part_seeds" tools/calibrate_r3ddiff_all.py || die "generator lacks --indexed_part_seeds"
rg -q -- "--selection_only" tools/score_cached_r3ddiff_samples.py || die "scorer lacks --selection_only"
rg -q -- "--selection_file" tools/score_cached_r3ddiff_samples.py || die "scorer lacks --selection_file"
"${PYTHON}" tools/check_r3ddiff_workspace.py --require-artifacts

mem_available_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
[ -n "${mem_available_kib}" ] || die "cannot read MemAvailable"
min_mem_kib=$((MIN_HOST_AVAILABLE_GIB * 1024 * 1024))
[ "${mem_available_kib}" -ge "${min_mem_kib}" ] || die "MemAvailable is below ${MIN_HOST_AVAILABLE_GIB} GiB"

disk_available_kib=$(df -Pk . | awk 'NR==2 {print $4}')
[ -n "${disk_available_kib}" ] || die "cannot read disk availability"
min_disk_kib=$((MIN_DISK_FREE_GIB * 1024 * 1024))
[ "${disk_available_kib}" -ge "${min_disk_kib}" ] || die "disk free space is below ${MIN_DISK_FREE_GIB} GiB"

compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null) || die "NVML compute-process query failed"
if [ -n "${compute_pids//[[:space:]]/}" ]; then
  die "GPU compute processes are already active: ${compute_pids}"
fi

gpu_snapshot=$(nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || die "NVML preflight failed"
gpu_count=0
while IFS=',' read -r idx name temp util used free_mib thermal; do
  idx=${idx// /}
  name=${name# }
  temp=${temp// /}
  util=${util// /}
  used=${used// /}
  free_mib=${free_mib// /}
  thermal=${thermal# }
  case ",${PHYSICAL_GPUS}," in
    *,"${idx}",*) ;;
    *) continue ;;
  esac
  gpu_count=$((gpu_count + 1))
  [ "${name}" = "NVIDIA GeForce RTX 2080 Ti" ] || die "unexpected GPU ${idx}: ${name}"
  [ "${temp}" -le "${MAX_START_TEMP_C}" ] || die "GPU ${idx} start temperature ${temp}C exceeds ${MAX_START_TEMP_C}C"
  [ "${util}" -le "${MAX_START_UTIL_PCT}" ] || die "GPU ${idx} start utilization ${util}% exceeds ${MAX_START_UTIL_PCT}%"
  [ "${used}" -le "${MAX_START_USED_MIB}" ] || die "GPU ${idx} start used memory ${used} MiB exceeds ${MAX_START_USED_MIB}"
  [ "${free_mib}" -ge "${MIN_START_FREE_MIB}" ] || die "GPU ${idx} start free memory ${free_mib} MiB below ${MIN_START_FREE_MIB}"
  [ "${thermal}" = "Not Active" ] || die "GPU ${idx} thermal slowdown is active"
done <<< "${gpu_snapshot}"
[ "${gpu_count}" -eq 4 ] || die "expected four selected GPUs, found ${gpu_count}"

"${PYTHON}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable; refusing CPU fallback")
if torch.cuda.device_count() != 4:
    raise SystemExit("expected four visible CUDA devices, got {}".format(torch.cuda.device_count()))
for index in range(4):
    props = torch.cuda.get_device_properties(index)
    if props.name != "NVIDIA GeForce RTX 2080 Ti":
        raise SystemExit("unexpected CUDA device {}: {}".format(index, props.name))
print("four-GPU CUDA preflight passed")
PY

mkdir -p "${OUTPUT_DIR}"
if [ ! -f "${MANIFEST}" ]; then
  for existing in "${OUTPUT_DIR}"/*; do
    [ -e "${existing}" ] || continue
    base=$(basename "${existing}")
    case "${base}" in
      "eval_full_4gpu_${RUN_ID}.log"|"eval_full_4gpu_${RUN_ID}.pid") ;;
      *) die "output root has an artifact but no immutable manifest: ${existing}" ;;
    esac
  done
fi

manifest_value() {
  printf '%s\n'     "dataset=Traffic"     "evidence_class=development_seen_complete_test"     "paper_level_eligible=0"     "protocol_limitation=traffic_power2_was_selected_after_test_guided_development"     "checkpoint=${CHECKPOINT}"     "checkpoint_sha256=${CHECKPOINT_SHA256}"     "checkpoint_size=1722101"     "memory_root=${MEMORY_ROOT}"     "train_archive_size=33438091819"     "val_archive_size=4461708479"     "test_archive_size=9444728787"     "train_queries=11753"     "validation_queries=1565"     "test_queries=3317"     "max_queries=0"     "channels=862"     "horizon=192"     "num_samples=100"     "sample_steps=20"     "seed=2021"     "validation_pair_seed=2022"     "test_pair_seed=2023"     "indexed_part_seed_mode=indexed_sha256_v1"     "top_k=5"     "start_t=30"     "x0_clip=3"     "base_noise_scale=0.75"     "uncert_noise_scale=1.0"     "uncert_noise_power=2.0"     "common_noise_sample=0.0"     "joint_uncert_weight=1.0"     "center_samples=prior"     "calibration_center=sample_mean"     "prior_shrink_mode=element_adaptive"     "shrink_alpha=1.5"     "prior_shrink_tau=1.5"     "retrieval_bank_scale=1.5"     "sum_scales=${SUM_SCALES}"     "residual_scales=${RESIDUAL_SCALES}"     "calibration_selection=complete_validation_only_before_test_generation"     "physical_gpus=${PHYSICAL_GPUS}"     "logical_data_parallel_devices=${DATA_PARALLEL_DEVICES}"     "eval_batch_size=${EVAL_BATCH_SIZE}"     "query_chunk_size=${QUERY_CHUNK_SIZE}"     "sample_chunk_size=${SAMPLE_CHUNK_SIZE}"     "strict_part_cache=1"     "parts_only=1"     "max_temp_c=${MAX_TEMP_C}"     "min_free_mib=${MIN_FREE_MIB}"     "min_host_available_gib=${MIN_HOST_AVAILABLE_GIB}"     "min_disk_free_gib=${MIN_DISK_FREE_GIB}"     "generator_sha256=$(sha256sum tools/calibrate_r3ddiff_sampling.py | awk '{print $1}')"     "scorer_sha256=$(sha256sum tools/score_cached_r3ddiff_samples.py | awk '{print $1}')"     "runner_sha256=$(sha256sum scripts/r3ddiff/eval_traffic_192_full_4gpu.sh | awk '{print $1}')"
}
expected_manifest=$(manifest_value)
expected_manifest="${expected_manifest}
train_archive_identity=${TRAIN_ARCHIVE_IDENTITY}
val_archive_identity=${VAL_ARCHIVE_IDENTITY}
test_archive_identity=${TEST_ARCHIVE_IDENTITY}
memory_setting_size=${MEMORY_SETTING_SIZE}
memory_setting_sha256=${MEMORY_SETTING_SHA256}
pair_cache_identity_version=1
max_start_temp_c=${MAX_START_TEMP_C}
min_start_free_mib=${MIN_START_FREE_MIB}
max_start_util_pct=${MAX_START_UTIL_PCT}
max_start_used_mib=${MAX_START_USED_MIB}
monitor_interval=${MONITOR_INTERVAL}"
if [ -f "${MANIFEST}" ]; then
  actual_manifest=$(<"${MANIFEST}")
  [ "${actual_manifest}" = "${expected_manifest}" ] || die "immutable run manifest differs; refusing cache reuse"
else
  printf '%s\n' "${expected_manifest}" > "${MANIFEST}"
fi

temporary_file=$(find "${OUTPUT_DIR}" -type f \( -name '*.tmp' -o -name '*.tmp.*' -o -name '*.partial' \) -print -quit)
[ -z "${temporary_file}" ] || die "incomplete temporary artifact requires manual review: ${temporary_file}"

verify_split_parts() {
  local split=$1
  local expected_rows=$2
  local memory_file=${MEMORY_ROOT}/${split}.npz
  local part_dir=${PART_CACHE_DIR}/${split}_sample_parts
  "${PYTHON}" - "${part_dir}" "${memory_file}" "${split}" "${expected_rows}" <<'PY'
import hashlib
import math
import pathlib
import re
import sys
import zipfile

import numpy as np
import numpy.lib.format as fmt

part_dir = pathlib.Path(sys.argv[1])
memory_path = pathlib.Path(sys.argv[2])
split = sys.argv[3]
expected_rows = int(sys.argv[4])
rows_per_part = 4
num_samples = 100
horizon = 192
channels = 862
sample_chunk_size = 100
base_seed = 2021
seed_mode = "indexed_sha256_v1"
part_re = re.compile(r"part_(\d+)\.npz$")


def member_header(path, key):
    with zipfile.ZipFile(path) as archive:
        with archive.open(key + ".npy") as handle:
            version = fmt.read_magic(handle)
            shape, _fortran, dtype = fmt._read_array_header(handle, version)
    return tuple(shape), str(dtype)


def chunk_seed(part_index):
    payload = "{}:{}:{}:{}:{}".format(base_seed, split, part_index, 0, sample_chunk_size).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


parts = sorted(part_dir.glob("part_*.npz"))
expected_parts = math.ceil(expected_rows / rows_per_part)
indices = [int(part_re.search(path.name).group(1)) for path in parts if part_re.search(path.name)]
if len(parts) != expected_parts or indices != list(range(expected_parts)):
    raise SystemExit("{} part coverage mismatch: found {} expected {}".format(split, len(parts), expected_parts))

with np.load(memory_path, allow_pickle=False) as memory:
    target = memory["y"].astype(np.float32, copy=False)
    mu = memory["mu"].astype(np.float32, copy=False)
    expected_memory_shape = (expected_rows, horizon, channels)
    if target.shape != expected_memory_shape or mu.shape != expected_memory_shape:
        raise SystemExit("{} memory y/mu shape mismatch".format(split))
    offset = 0
    for part_index, path in enumerate(parts):
        rows = min(rows_per_part, expected_rows - offset)
        sample_shape, sample_dtype = member_header(path, "samples")
        prior_shape, prior_dtype = member_header(path, "prior_y")
        expected_sample_shape = (rows, num_samples, horizon, channels)
        expected_target_shape = (rows, horizon, channels)
        if sample_shape != expected_sample_shape or sample_dtype != "float32":
            raise SystemExit("{} sample header mismatch: {}".format(path, (sample_shape, sample_dtype)))
        if prior_shape != expected_target_shape or prior_dtype != "float32":
            raise SystemExit("{} prior header mismatch".format(path))
        with np.load(path, allow_pickle=False) as loaded:
            required = {"samples", "target", "mu", "prior_y", "sample_chunk_size", "split_name", "part_index", "rng_seed_mode"}
            if not required.issubset(loaded.files):
                raise SystemExit("{} missing required members".format(path))
            part_target = loaded["target"]
            part_mu = loaded["mu"]
            if part_target.shape != expected_target_shape or part_mu.shape != expected_target_shape:
                raise SystemExit("{} target/mu shape mismatch".format(path))
            if not np.array_equal(part_target, target[offset:offset + rows]):
                raise SystemExit("{} target order/content mismatch".format(path))
            if not np.array_equal(part_mu, mu[offset:offset + rows]):
                raise SystemExit("{} mu order/content mismatch".format(path))
            if int(loaded["sample_chunk_size"].item()) != sample_chunk_size:
                raise SystemExit("{} chunk-size mismatch".format(path))
            if str(loaded["split_name"].item()) != split:
                raise SystemExit("{} split metadata mismatch".format(path))
            if int(loaded["part_index"].item()) != part_index:
                raise SystemExit("{} part-index metadata mismatch".format(path))
            if str(loaded["rng_seed_mode"].item()) != seed_mode:
                raise SystemExit("{} seed-mode metadata mismatch".format(path))

        chunk_dir = pathlib.Path(str(path) + ".chunks")
        chunks = sorted(chunk_dir.glob("sample_*.npz"))
        if [item.name for item in chunks] != ["sample_00000.npz"]:
            raise SystemExit("{} chunk coverage mismatch".format(path))
        chunk_path = chunks[0]
        chunk_shape, chunk_dtype = member_header(chunk_path, "residual_samples")
        if chunk_shape != expected_sample_shape or chunk_dtype != "float32":
            raise SystemExit("{} residual chunk header mismatch".format(chunk_path))
        with np.load(chunk_path, allow_pickle=False) as chunk:
            if int(chunk["sample_offset"].item()) != 0:
                raise SystemExit("{} sample offset mismatch".format(chunk_path))
            if int(chunk["sample_chunk_size"].item()) != sample_chunk_size:
                raise SystemExit("{} sample chunk size mismatch".format(chunk_path))
            if str(chunk["rng_seed_mode"].item()) != seed_mode:
                raise SystemExit("{} chunk seed mode mismatch".format(chunk_path))
            if int(chunk["rng_seed"].item()) != chunk_seed(part_index):
                raise SystemExit("{} indexed RNG seed mismatch".format(chunk_path))
        offset += rows

if offset != expected_rows:
    raise SystemExit("{} row coverage mismatch".format(split))
print("{} verified: {} rows / {} contiguous parts / exact target-mu order".format(split, expected_rows, expected_parts))
PY
}

if [ -f "${COMPLETION_MARKER}" ]; then
  [ -f "${SELECTION_FILE}" ] || die "completion marker exists without validation selection"
  [ -f "${OUTPUT_DIR}/calibration_index.json" ] || die "completion marker exists without calibration index"
  [ -f "${RAW_OUTPUT_DIR}/sum_decomp_crps/calibration_metrics.json" ] || die "completion marker exists without raw metrics"
  rg -Fxq -- "evidence_class=development_seen_complete_test" "${COMPLETION_MARKER}" || die "completion evidence class mismatch"
  rg -Fxq -- "paper_level_eligible=0" "${COMPLETION_MARKER}" || die "completion eligibility mismatch"
  rg -Fxq -- "manifest_sha256=$(sha256sum "${MANIFEST}" | awk '{print $1}')" "${COMPLETION_MARKER}" || die "completion manifest hash mismatch"
  rg -Fxq -- "selection_sha256=$(sha256sum "${SELECTION_FILE}" | awk '{print $1}')" "${COMPLETION_MARKER}" || die "completion selection hash mismatch"
  rg -Fxq -- "calibration_index_sha256=$(sha256sum "${OUTPUT_DIR}/calibration_index.json" | awk '{print $1}')" "${COMPLETION_MARKER}" || die "completion calibration-index hash mismatch"
  rg -Fxq -- "raw_metrics_sha256=$(sha256sum "${RAW_OUTPUT_DIR}/sum_decomp_crps/calibration_metrics.json" | awk '{print $1}')" "${COMPLETION_MARKER}" || die "completion raw-metrics hash mismatch"
  verify_split_parts val 1565
  verify_split_parts test 3317
  echo "Existing completed development-seen Traffic cache verified; nothing launched."
  exit 0
fi

MONITOR_FILE=${OUTPUT_DIR}/gpu_monitor_${RUN_ID}.tsv
[ ! -e "${MONITOR_FILE}" ] || die "monitor file already exists: ${MONITOR_FILE}"
( set -o noclobber; printf 'timestamp\tphase\tchild_pid\tindex\ttemp_c\tutil_pct\tused_mib\tfree_mib\tthermal_slowdown\n' > "${MONITOR_FILE}" )

generate_split() {
  local split=$1
  exec env CUDA_VISIBLE_DEVICES="${PHYSICAL_GPUS}" "${PYTHON}" -u tools/calibrate_r3ddiff_all.py     --checkpoint "${CHECKPOINT}"     --output_dir "${OUTPUT_DIR}"     --max_queries 0     --top_k 5     --num_samples 100     --sample_steps 20     --start_t 30     --x0_clip 3     --base_noise_scale 0.75     --uncert_noise_scale 1.0     --uncert_noise_power 2.0     --common_noise_sample 0.0     --joint_uncert_weight 1.0     --center_samples prior     --calibration_center sample_mean     --shrink_alpha 1.5     --prior_shrink_mode element_adaptive     --prior_shrink_tau 1.5     --retrieval_bank_scale 1.5     --eval_batch_size "${EVAL_BATCH_SIZE}"     --sample_chunk_size "${SAMPLE_CHUNK_SIZE}"     --query_chunk_size "${QUERY_CHUNK_SIZE}"     --sample_part_cache_dir "${PART_CACHE_DIR}"     --seed 2021     --device cuda     --data_parallel_devices "${DATA_PARALLEL_DEVICES}"     --generate_only_split "${split}"     --parts_only     --strict_part_cache     --indexed_part_seeds
}

monitor_generation() {
  local phase=$1
  generate_split "${phase}" &
  local child_pid=$!
  local monitor_failed=0
  while kill -0 "${child_pid}" 2>/dev/null; do
    local snapshot
    snapshot=$(nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.free,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null) || {
      echo "NVML monitoring failed; stopping ${phase} generation." >&2
      monitor_failed=1
      kill -TERM "${child_pid}" 2>/dev/null || true
      break
    }
    local now
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    local seen=0
    while IFS=',' read -r idx temp util used free_mib thermal; do
      idx=${idx// /}
      temp=${temp// /}
      util=${util// /}
      used=${used// /}
      free_mib=${free_mib// /}
      thermal=${thermal# }
      case ",${PHYSICAL_GPUS}," in
        *,"${idx}",*) ;;
        *) continue ;;
      esac
      seen=$((seen + 1))
      case "${temp}:${util}:${used}:${free_mib}" in
        :*|*::*|*:|*[!0-9:]*)
          echo "Malformed NVML numeric field for GPU ${idx}; stopping." >&2
          monitor_failed=1
          kill -TERM "${child_pid}" 2>/dev/null || true
          continue
          ;;
      esac
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n'         "${now}" "${phase}" "${child_pid}" "${idx}" "${temp}" "${util}" "${used}" "${free_mib}" "${thermal}" >> "${MONITOR_FILE}" || {
          echo "Failed to append GPU monitor; stopping." >&2
          monitor_failed=1
          kill -TERM "${child_pid}" 2>/dev/null || true
        }
      if [ "${temp}" -ge "${MAX_TEMP_C}" ] || [ "${free_mib}" -lt "${MIN_FREE_MIB}" ] || [ "${thermal}" != "Not Active" ]; then
        echo "GPU safety stop: phase=${phase} gpu=${idx} temp=${temp}C free=${free_mib}MiB thermal=${thermal}" >&2
        monitor_failed=1
        kill -TERM "${child_pid}" 2>/dev/null || true
      fi
    done <<< "${snapshot}"
    if [ "${seen}" -ne 4 ]; then
      echo "NVML snapshot omitted a selected GPU; stopping." >&2
      monitor_failed=1
      kill -TERM "${child_pid}" 2>/dev/null || true
    fi
    [ "${monitor_failed}" = "0" ] || break
    sleep "${MONITOR_INTERVAL}"
  done
  set +e
  wait "${child_pid}"
  local child_rc=$?
  set -e
  if [ "${monitor_failed}" != "0" ]; then
    return 86
  fi
  return "${child_rc}"
}

monitor_generation val
verify_split_parts val 1565

"${PYTHON}" -u tools/score_cached_r3ddiff_samples.py   --cache_dir "${OUTPUT_DIR}"   --validation_cache_dir "${OUTPUT_DIR}"   --output_dir "${OUTPUT_DIR}"   --sum_scales "${SUM_SCALES}"   --residual_scales "${RESIDUAL_SCALES}"   --select_metrics "crps crps_sum"   --chunk_size 1   --force_parts   --selection_only   --selection_file "${SELECTION_FILE}"

"${PYTHON}" - "${SELECTION_FILE}" <<'PY'
import json
import sys
selection = json.load(open(sys.argv[1], encoding="utf-8"))
if selection.get("validation_num_rows") != 1565 or selection.get("num_samples") != 100:
    raise SystemExit("frozen validation selection coverage mismatch")
if {row.get("metric") for row in selection.get("selected", [])} != {"crps", "crps_sum"}:
    raise SystemExit("frozen validation selection metrics mismatch")
print("validation-only Traffic selection frozen before test generation")
PY
selection_sha_before=$(sha256sum "${SELECTION_FILE}" | awk '{print $1}')

monitor_generation test
verify_split_parts test 3317
selection_sha_after_generation=$(sha256sum "${SELECTION_FILE}" | awk '{print $1}')
[ "${selection_sha_after_generation}" = "${selection_sha_before}" ] || die "validation selection changed during test generation"

"${PYTHON}" -u tools/score_cached_r3ddiff_samples.py   --cache_dir "${OUTPUT_DIR}"   --validation_cache_dir "${OUTPUT_DIR}"   --test_cache_dir "${OUTPUT_DIR}"   --output_dir "${OUTPUT_DIR}"   --sum_scales "${SUM_SCALES}"   --residual_scales "${RESIDUAL_SCALES}"   --select_metrics "crps crps_sum"   --chunk_size 1   --force_parts   --selection_file "${SELECTION_FILE}"

RAW_OUTPUT_DIR=${OUTPUT_DIR}/raw_scale_1
"${PYTHON}" -u tools/score_cached_r3ddiff_samples.py   --cache_dir "${OUTPUT_DIR}"   --validation_cache_dir "${OUTPUT_DIR}"   --test_cache_dir "${OUTPUT_DIR}"   --output_dir "${RAW_OUTPUT_DIR}"   --sum_scales "1.0"   --residual_scales "1.0"   --select_metrics "crps"   --chunk_size 1   --force_parts   --selection_file "${RAW_OUTPUT_DIR}/validation_selection.json"

selection_sha_final=$(sha256sum "${SELECTION_FILE}" | awk '{print $1}')
[ "${selection_sha_final}" = "${selection_sha_before}" ] || die "validation selection changed during final scoring"
[ -f "${OUTPUT_DIR}/calibration_index.json" ] || die "calibrated scoring did not write calibration_index.json"
[ -f "${RAW_OUTPUT_DIR}/sum_decomp_crps/calibration_metrics.json" ] || die "raw scale scoring output is missing"

completion_value=$(
  printf '%s\n'     "completed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"     "evidence_class=development_seen_complete_test"     "paper_level_eligible=0"     "manifest_sha256=$(sha256sum "${MANIFEST}" | awk '{print $1}')"     "selection_sha256=${selection_sha_final}"     "calibration_index_sha256=$(sha256sum "${OUTPUT_DIR}/calibration_index.json" | awk '{print $1}')"     "raw_metrics_sha256=$(sha256sum "${RAW_OUTPUT_DIR}/sum_decomp_crps/calibration_metrics.json" | awk '{print $1}')"
)
( set -o noclobber; printf '%s\n' "${completion_value}" > "${COMPLETION_MARKER}" )

echo "Traffic development-seen complete-test sampling and scoring completed."
echo "This output is not eligible for paper-level untouched-test reporting."
