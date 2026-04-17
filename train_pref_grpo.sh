#!/bin/bash
# =================================================================
# Pref-GRPO Two-Stage Training Launch Script
# =================================================================
#
# Option 1: Run both stages sequentially
# Option 2: Run stage 2 only (from a pre-trained stage-1 checkpoint)
#
# Requires: 8x H200 GPUs (adjust num_processes accordingly)
# =================================================================

export MODEL_NAME="black-forest-labs/FLUX.1-Kontext-dev"
export STAGE1_OUTPUT="./output_stage1"
export GRPO_OUTPUT="./output_grpo"

# ========================
# Option 1: Both stages
# ========================
accelerate launch --num_processes=8 --mixed_precision=bf16 \
    train_pref_grpo.py \
    --stage both \
    --pretrained_model_name_or_path $MODEL_NAME \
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
    \
    `# ---- Stage 1 args ----` \
    --output_dir $STAGE1_OUTPUT \
    --max_train_steps 12000 \
    --learning_rate 1e-4 \
    --train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --checkpointing_steps 500 \
    --lr_scheduler constant \
    --lr_warmup_steps 500 \
    --weighting_scheme none \
    --rank 128 \
    --lora_alpha 128 \
    --lora_num 1 \
    --guidance_scale 3.5 \
    \
    `# ---- Stage 2 (GRPO) args ----` \
    --grpo_output_dir $GRPO_OUTPUT \
    --grpo_max_steps 2000 \
    --grpo_lr 1e-6 \
    --group_size 4 \
    --num_rollout_steps 25 \
    --sde_noise_a 0.7 \
    --kl_coef 0.04 \
    --clip_range 0.2 \
    --grpo_gradient_accumulation_steps 8 \
    --grpo_save_steps 200 \
    --reward_type clip_dino \
    --reward_clip_weight 0.5 \
    --reward_dino_weight 0.5 \
    --grpo_guidance_scale 3.5


# ========================
# Option 2: Stage 2 only (uncomment below, comment above)
# ========================
# export STAGE1_CKPT="./output_stage1/checkpoint-12000"
#
# accelerate launch --num_processes=6 --mixed_precision=bf16 \
#     train_pref_grpo.py \
#     --stage 2 \
#     --pretrained_model_name_or_path $MODEL_NAME \
#     --use_eeg \
#     --eeg_encoder_type full \
#     --eeg_adapter_type dual \
#     --instance_prompt "eeg style transfer" \
#     --resolution 512 \
#     --cond_size 512 \
#     --seed 42 \
#     --mixed_precision bf16 \
#     --allow_tf32 \
#     --gradient_checkpointing \
#     --report_to tensorboard \
#     \
#     --stage1_ckpt $STAGE1_CKPT \
#     --grpo_output_dir $GRPO_OUTPUT \
#     --grpo_max_steps 2000 \
#     --grpo_lr 1e-6 \
#     --group_size 4 \
#     --num_rollout_steps 25 \
#     --sde_noise_a 0.7 \
#     --kl_coef 0.04 \
#     --clip_range 0.2 \
#     --grpo_gradient_accumulation_steps 8 \
#     --grpo_save_steps 200 \
#     --reward_type clip_dino \
#     --reward_clip_weight 0.5 \
#     --reward_dino_weight 0.5 \
#     --grpo_guidance_scale 3.5 \
#     --rank 128 \
#     --lora_alpha 128 \
#     --lora_num 1
