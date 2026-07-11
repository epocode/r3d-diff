#!/usr/bin/env bash

set -euo pipefail

GPU=${GPU:-2}
export CUDA_VISIBLE_DEVICES=$GPU

PYTHON=${PYTHON:-"uv run python"}
DATASETS=${DATASETS:-"ETTm1 Weather Traffic"}
HORIZONS=${HORIZONS:-"192"}
CONSISTENCY_WEIGHTS=${CONSISTENCY_WEIGHTS:-"0 0.002 0.005"}
TOP_KS=${TOP_KS:-"5"}
SHRINK_ALPHAS=${SHRINK_ALPHAS:-"0.08"}
PRIOR_SHRINK_MODES=${PRIOR_SHRINK_MODES:-"global"}
PRIOR_SHRINK_TAUS=${PRIOR_SHRINK_TAUS:-"0.5"}
SOFTMAX_TEMPERATURES=${SOFTMAX_TEMPERATURES:-"0.15"}
RETRIEVAL_BANK_SCALE=${RETRIEVAL_BANK_SCALE:-"1.0"}
COMMON_NOISE_TRAINS=${COMMON_NOISE_TRAINS:-"0 0.25"}
JOINT_UNCERT_WEIGHTS=${JOINT_UNCERT_WEIGHTS:-"0 1"}
COMMON_HEAD_SCALES=${COMMON_HEAD_SCALES:-"0 0.5"}
CALIBRATION_METRICS=${CALIBRATION_METRICS:-"crps crps_sum"}
CALIBRATION_MODES=${CALIBRATION_MODES:-"sum_decomp retrieval_blend"}
MAX_TRAIN_QUERIES=${MAX_TRAIN_QUERIES:-8192}
MAX_VAL_QUERIES=${MAX_VAL_QUERIES:-2048}
MAX_TEST_QUERIES=${MAX_TEST_QUERIES:-2048}
EPOCHS=${EPOCHS:-10}
TRAIN_NUM_SAMPLES=${TRAIN_NUM_SAMPLES:-20}
TRAIN_SAMPLE_STEPS=${TRAIN_SAMPLE_STEPS:-20}
CALIB_MAX_QUERIES=${CALIB_MAX_QUERIES:-2048}
CALIB_NUM_SAMPLES=${CALIB_NUM_SAMPLES:-50}
CALIB_SAMPLE_STEPS=${CALIB_SAMPLE_STEPS:-20}
HIDDEN=${HIDDEN:-128}
LAYERS=${LAYERS:-3}
MAX_CHANNELS=${MAX_CHANNELS:-0}
PAIR_CORR_CHANNELS=${PAIR_CORR_CHANNELS:-0}

run_one() {
  local dataset=$1
  local pred_len=$2
  local root_path=$3
  local data_path=$4
  local data=$5
  local model_prefix=$6
  local model_data_name=$7
  local seq_len=$8
  local channels=$9
  local memory_dir=${10}
  local base_out=${11}
  local batch_size=${12}
  local eval_batch_size=${13}

  if [ ! -f "${memory_dir}/train.npz" ] || [ ! -f "${memory_dir}/val.npz" ] || [ ! -f "${memory_dir}/test.npz" ]; then
    ${PYTHON} -u tools/export_residual_memory.py \
      --task_name long_term_forecast \
      --model PatchTST \
      --model_id "${model_prefix}_${seq_len}_${pred_len}" \
      --data "${data}" \
      --root_path "${root_path}" \
      --data_path "${data_path}" \
      --features M \
      --seq_len "${seq_len}" \
      --label_len 48 \
      --pred_len "${pred_len}" \
      --enc_in "${channels}" \
      --dec_in "${channels}" \
      --c_out "${channels}" \
      --d_model 128 \
      --n_heads 16 \
      --e_layers 3 \
      --d_layers 1 \
      --d_ff 256 \
      --dropout 0.2 \
      --fc_dropout 0.2 \
      --head_dropout 0 \
      --patch_len 16 \
      --stride 8 \
      --factor 3 \
      --embed timeF \
      --des Exp \
      --batch_size "${eval_batch_size}" \
      --gpu 0 \
      --splits train,val,test \
      --output_dir "${memory_dir}"
  fi

  for consistency_weight in ${CONSISTENCY_WEIGHTS}; do
    for top_k in ${TOP_KS}; do
      for shrink_alpha in ${SHRINK_ALPHAS}; do
        for prior_shrink_mode in ${PRIOR_SHRINK_MODES}; do
          for prior_shrink_tau in ${PRIOR_SHRINK_TAUS}; do
            for softmax_temperature in ${SOFTMAX_TEMPERATURES}; do
              for common_noise_train in ${COMMON_NOISE_TRAINS}; do
                for joint_uncert_weight in ${JOINT_UNCERT_WEIGHTS}; do
                  for common_head_scale in ${COMMON_HEAD_SCALES}; do
                    local channel_tag=""
                    if [ "${MAX_CHANNELS}" != "0" ]; then
                      channel_tag="${channel_tag}_mc${MAX_CHANNELS}"
                    fi
                    if [ "${PAIR_CORR_CHANNELS}" != "0" ]; then
                      channel_tag="${channel_tag}_pc${PAIR_CORR_CHANNELS}"
                    fi
                    local out_dir="${base_out}_tk${top_k}_sa${shrink_alpha}_ps${prior_shrink_mode}_pt${prior_shrink_tau}_st${softmax_temperature}_cw${consistency_weight}_cn${common_noise_train}_ju${joint_uncert_weight}_ch${common_head_scale}${channel_tag}"
                    if [ ! -f "${out_dir}/r3ddiff_v0.pt" ]; then
                      ${PYTHON} -u tools/train_r3ddiff_v0.py \
                        --memory_dir "${memory_dir}" \
                        --output_dir "${out_dir}" \
                        --prior_mode similarity \
                        --shrink_alpha "${shrink_alpha}" \
                        --prior_shrink_mode "${prior_shrink_mode}" \
                        --prior_shrink_tau "${prior_shrink_tau}" \
                        --softmax_temperature "${softmax_temperature}" \
                        --top_k "${top_k}" \
                        --max_train_queries "${MAX_TRAIN_QUERIES}" \
                        --max_val_queries "${MAX_VAL_QUERIES}" \
                        --max_test_queries "${MAX_TEST_QUERIES}" \
                        --max_channels "${MAX_CHANNELS}" \
                        --pair_corr_channels "${PAIR_CORR_CHANNELS}" \
                        --diffusion_mode ddpm \
                        --diffusion_steps 50 \
                        --sample_steps "${TRAIN_SAMPLE_STEPS}" \
                        --num_samples "${TRAIN_NUM_SAMPLES}" \
                        --epochs "${EPOCHS}" \
                        --batch_size "${batch_size}" \
                        --eval_batch_size "${eval_batch_size}" \
                        --hidden "${HIDDEN}" \
                        --layers "${LAYERS}" \
                        --heads 4 \
                        --init_mode prior \
                        --start_t 30 \
                        --x0_clip 3 \
                        --base_noise_scale 1 \
                        --uncert_noise_scale 3 \
                        --common_noise_train "${common_noise_train}" \
                        --common_noise_sample "${common_noise_train}" \
                        --joint_uncert_weight "${joint_uncert_weight}" \
                        --common_head_scale "${common_head_scale}" \
                        --center_samples prior \
                        --consistency_weight "${consistency_weight}" \
                        --consistency_tau 0.5 \
                        --consistency_temperature 0.1 \
                        --device cuda
                    fi

                    ${PYTHON} -u tools/calibrate_r3ddiff_all.py \
                      --checkpoint "${out_dir}/r3ddiff_v0.pt" \
                      --output_dir "${out_dir}_calibrated" \
                      --max_queries "${CALIB_MAX_QUERIES}" \
                      --top_k "${top_k}" \
                      --num_samples "${CALIB_NUM_SAMPLES}" \
                      --sample_steps "${CALIB_SAMPLE_STEPS}" \
                      --start_t 30 \
                      --x0_clip 3 \
                      --base_noise_scale 1 \
                      --uncert_noise_scale 3 \
                      --common_noise_sample "${common_noise_train}" \
                      --joint_uncert_weight "${joint_uncert_weight}" \
                      --center_samples prior \
                      --calibration_center sample_mean \
                      --calibration_modes "${CALIBRATION_MODES}" \
                      --select_metrics "${CALIBRATION_METRICS}" \
                      --prior_shrink_mode "${prior_shrink_mode}" \
                      --prior_shrink_tau "${prior_shrink_tau}" \
                      --retrieval_bank_scale "${RETRIEVAL_BANK_SCALE}" \
                      --scales "0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.35 1.5 1.75 2.0" \
                      --sum_scales "0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0" \
                      --residual_scales "0.5 0.75 1.0 1.25 1.5 2.0" \
                      --gen_scales "0.0 0.5 0.75 1.0 1.25 1.5" \
                      --retrieval_scales "0.0 0.25 0.5 0.75 1.0 1.5 2.0" \
                      --eval_batch_size "${eval_batch_size}" \
                      --device cuda
                  done
                done
              done
            done
          done
        done
      done
    done
  done
}

for dataset in ${DATASETS}; do
  for pred_len in ${HORIZONS}; do
    case "${dataset}" in
      ETTm1)
        run_one ETTm1 "${pred_len}" ./dataset/ETT-small/ ETTm1.csv ETTm1 ETTm1 ETTm1 336 7 \
          "r3ddiff_memory/long_term_forecast_ETTm1_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/ETTm1_336_${pred_len}_PatchTST_R3DDiff" \
          128 128
        ;;
      Weather)
        run_one Weather "${pred_len}" ./dataset/weather/ weather.csv custom weather custom 336 21 \
          "r3ddiff_memory/long_term_forecast_weather_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/weather_336_${pred_len}_PatchTST_R3DDiff" \
          128 128
        ;;
      Traffic)
        run_one Traffic "${pred_len}" ./dataset/traffic/ traffic.csv custom traffic custom 336 862 \
          "r3ddiff_memory/long_term_forecast_traffic_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/traffic_336_${pred_len}_PatchTST_R3DDiff" \
          32 32
        ;;
      Electricity|ECL)
        run_one Electricity "${pred_len}" ./dataset/electricity/ electricity.csv custom ECL custom 336 321 \
          "r3ddiff_memory/long_term_forecast_ECL_336_${pred_len}_PatchTST_R3DStrongBackbone" \
          "r3ddiff_analysis/ECL_336_${pred_len}_PatchTST_R3DDiff" \
          32 32
        ;;
      *)
        echo "Unknown dataset ${dataset}" >&2
        exit 1
        ;;
    esac
  done
done
