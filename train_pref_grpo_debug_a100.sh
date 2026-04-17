#!/bin/bash
set -euo pipefail

# Single-A100 debug launcher.
# Usage:
#   bash train_pref_grpo_debug_a100.sh
#   STAGE=2 STAGE1_CKPT=./debug_output_stage1/checkpoint-10 bash train_pref_grpo_debug_a100.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODEL_NAME="${MODEL_NAME:-black-forest-labs/FLUX.1-Kontext-dev}"
export STAGE="${STAGE:-both}"
export STAGE1_OUTPUT="${STAGE1_OUTPUT:-./debug_output_stage1}"
export GRPO_OUTPUT="${GRPO_OUTPUT:-./debug_output_grpo}"
export EEG_DATASET_PATH="${EEG_DATASET_PATH:-./1108_04valstyle/train_multi.pt}"
export ORIGINAL_PKL_PATH="${ORIGINAL_PKL_PATH:-./original (1).pkl}"
export TRANSFORMED_PKL_PATH="${TRANSFORMED_PKL_PATH:-./transformed (1).pkl}"
export EEG_MEAN_PATH="${EEG_MEAN_PATH:-./eeg_mean.npy}"
export EEG_STD_PATH="${EEG_STD_PATH:-./eeg_std.npy}"

EXTRA_ARGS=()
if [[ "${STAGE}" == "2" ]]; then
  export STAGE1_CKPT="${STAGE1_CKPT:-${STAGE1_OUTPUT}/checkpoint-10}"
  EXTRA_ARGS+=(--stage1_ckpt "${STAGE1_CKPT}")
fi

accelerate launch --num_processes=1 --mixed_precision=bf16 \
  train_pref_grpo.py \
  --stage "${STAGE}" \
  --pretrained_model_name_or_path "${MODEL_NAME}" \
  --use_eeg \
  --eeg_encoder_type full \
  --eeg_adapter_type dual \
  --instance_prompt "eeg style transfer" \
  --resolution 512 \
  --cond_size 512 \
  --seed 42 \
  --mixed_precision bf16 \
  --allow_tf32 \
  --gradient_checkpointing \
  --report_to tensorboard \
  --dataloader_num_workers 0 \
  --eeg_dataset_path "${EEG_DATASET_PATH}" \
  --original_pkl_path "${ORIGINAL_PKL_PATH}" \
  --transformed_pkl_path "${TRANSFORMED_PKL_PATH}" \
  --eeg_mean_path "${EEG_MEAN_PATH}" \
  --eeg_std_path "${EEG_STD_PATH}" \
  --output_dir "${STAGE1_OUTPUT}" \
  --max_train_steps 10 \
  --learning_rate 1e-4 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --checkpointing_steps 10 \
  --lr_scheduler constant \
  --lr_warmup_steps 0 \
  --weighting_scheme none \
  --rank 128 \
  --lora_alpha 128 \
  --lora_num 1 \
  --guidance_scale 3.5 \
  --grpo_output_dir "${GRPO_OUTPUT}" \
  --grpo_max_steps 10 \
  --grpo_lr 1e-6 \
  --group_size 2 \
  --num_rollout_steps 8 \
  --sde_noise_a 0.7 \
  --kl_coef 0.04 \
  --clip_range 0.2 \
  --grpo_gradient_accumulation_steps 1 \
  --grpo_save_steps 10 \
  --reward_type clip_dino \
  --reward_clip_weight 0.5 \
  --reward_dino_weight 0.5 \
  --grpo_guidance_scale 3.5 \
  "${EXTRA_ARGS[@]}"
