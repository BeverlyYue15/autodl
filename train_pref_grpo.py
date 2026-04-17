#!/usr/bin/env python
# coding=utf-8
"""
Pref-GRPO: Two-stage training for EEG-guided image generation.

Stage 1: Supervised flow matching training (delegates to train_style.py)
Stage 2: Flow-GRPO-style preference fine-tuning

Usage:
  # Run both stages sequentially
  accelerate launch train_pref_grpo.py --stage both \
      --pretrained_model_name_or_path black-forest-labs/FLUX.1-Kontext-dev \
      --use_eeg --instance_prompt "eeg style transfer" \
      --output_dir ./output_stage1 \
      --grpo_output_dir ./output_grpo \
      --grpo_max_steps 2000

  # Run only stage 2 from a stage-1 checkpoint
  accelerate launch train_pref_grpo.py --stage 2 \
      --pretrained_model_name_or_path black-forest-labs/FLUX.1-Kontext-dev \
      --use_eeg \
      --stage1_ckpt ./output_stage1/checkpoint-12000 \
      --grpo_output_dir ./output_grpo \
      --grpo_max_steps 2000

Reference: Pref-GRPO (arXiv:2508.20751)
"""

import argparse
import copy
import itertools
import json
import logging
import math
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    ProjectConfiguration,
    set_seed,
)
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import free_memory
from diffusers.utils.torch_utils import is_compiled_module
from safetensors.torch import save_file

from src.easycontrol_pipeline import FluxKontextPipeline, calculate_shift, retrieve_timesteps
from src.transformer_flux import FluxTransformer2DModel
from src.lora_helper import load_checkpoint, update_model_with_lora
from src.layers import (
    MultiDoubleStreamBlockLoraProcessor,
    MultiSingleStreamBlockLoraProcessor,
    FluxAttnProcessor2_0,
)
from Encoder import EEGEncoder, SimpleEEGEncoder
from loongx_adapter import DualEEGAdapter, SingleEEGAdapter

# Reuse dataset and helpers from train_style
from train_style import (
    parse_args as parse_base_args,
    main as train_stage1_main,
    EEGImageToImageDataset,
    collate_fn_eeg,
    eeg_adapter_decode,
    import_model_class_from_model_name_or_path,
    encode_prompt,
    tokenize_prompt,
)

logger = get_logger(__name__)

CHECKPOINT_SIGNATURE_FILE = "training_signature.json"


def build_checkpoint_signature(args):
    return {
        "checkpoint_format_version": 1,
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "revision": args.revision,
        "variant": args.variant,
        "use_eeg": bool(args.use_eeg),
        "eeg_encoder_type": args.eeg_encoder_type,
        "eeg_adapter_type": args.eeg_adapter_type,
        "rank": list(args.rank) if isinstance(args.rank, (list, tuple)) else args.rank,
        "lora_alpha": list(args.lora_alpha) if isinstance(args.lora_alpha, (list, tuple)) else args.lora_alpha,
        "lora_num": args.lora_num,
        "cond_size": args.cond_size,
    }


def save_checkpoint_signature(save_dir, args, stage):
    payload = build_checkpoint_signature(args)
    payload["stage"] = stage
    signature_path = os.path.join(save_dir, CHECKPOINT_SIGNATURE_FILE)
    with open(signature_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def validate_checkpoint_compatibility(args, ckpt_dir):
    signature_path = os.path.join(ckpt_dir, CHECKPOINT_SIGNATURE_FILE)
    if not os.path.exists(signature_path):
        logger.warning(
            "No checkpoint signature found at %s; skipping compatibility validation.",
            signature_path,
        )
        return

    with open(signature_path, "r", encoding="utf-8") as f:
        saved_signature = json.load(f)

    current_signature = build_checkpoint_signature(args)
    mismatches = []
    for key, current_value in current_signature.items():
        if key not in saved_signature:
            continue
        if saved_signature[key] != current_value:
            mismatches.append((key, saved_signature[key], current_value))

    if mismatches:
        mismatch_lines = [
            f"{key}: checkpoint={saved_value!r}, current_run={current_value!r}"
            for key, saved_value, current_value in mismatches
        ]
        raise ValueError(
            "Checkpoint compatibility check failed. The current Stage 2 configuration does not match the saved "
            "checkpoint structure:\n" + "\n".join(mismatch_lines)
        )


# ============================================================================
#  GRPO-specific argument parser
# ============================================================================

def parse_grpo_args():
    """Extend base args with Pref-GRPO specific parameters."""
    parser = argparse.ArgumentParser(
        description="Two-stage training: Supervised + Pref-GRPO",
        parents=[],  # We'll build on top of base args
    )

    # --- Stage control ---
    parser.add_argument(
        "--stage", type=str, default="both", choices=["1", "2", "both"],
        help="Which stage(s) to run. '1'=supervised only, '2'=GRPO only, 'both'=sequential."
    )
    parser.add_argument(
        "--stage1_ckpt", type=str, default=None,
        help="Path to a stage-1 or GRPO checkpoint directory (containing lora.safetensors, "
             "eeg_encoder_weights.pt, eeg_adapter_weights.pt). "
             "Required when --stage=2. When --stage=both, auto-detected from stage-1 output."
    )

    # --- GRPO hyperparameters ---
    parser.add_argument("--group_size", type=int, default=4,
                        help="Number of images per rollout group G (paper uses 8, 4 for less VRAM)")
    parser.add_argument("--num_rollout_steps", type=int, default=25,
                        help="Number of SDE sampling steps per rollout")
    parser.add_argument("--sde_noise_a", type=float, default=0.7,
                        help="Noise level scalar 'a' for SDE conversion (σ_t = a * sqrt(t/(1-t)))")
    parser.add_argument("--kl_coef", type=float, default=0.04,
                        help="KL divergence coefficient β")
    parser.add_argument("--clip_range", type=float, default=0.2,
                        help="PPO-style clipping range ε")
    parser.add_argument("--grpo_lr", type=float, default=1e-6,
                        help="Learning rate for GRPO stage")
    parser.add_argument("--grpo_max_steps", type=int, default=2000,
                        help="Maximum training steps for GRPO stage")
    parser.add_argument("--grpo_gradient_accumulation_steps", type=int, default=8,
                        help="Gradient accumulation for GRPO (compensates smaller batch)")
    parser.add_argument("--grpo_save_steps", type=int, default=200,
                        help="Save checkpoint every N steps in GRPO stage")
    parser.add_argument("--grpo_output_dir", type=str, default="./output_grpo",
                        help="Output directory for GRPO stage checkpoints")
    parser.add_argument("--grpo_guidance_scale", type=float, default=3.5,
                        help="Classifier-free guidance scale for rollout")
    parser.add_argument("--adv_clip_max", type=float, default=5.0,
                        help="Clip advantages to [-adv_clip_max, adv_clip_max] before GRPO update")

    # --- Reward model ---
    parser.add_argument("--reward_type", type=str, default="clip_dino",
                        choices=["clip_dino", "image_reward", "custom"],
                        help="Reward model type for scoring generated images")
    parser.add_argument("--reward_clip_weight", type=float, default=0.5,
                        help="Weight for CLIP similarity in combined reward")
    parser.add_argument("--reward_dino_weight", type=float, default=0.5,
                        help="Weight for DINO similarity in combined reward")

    # --- All base args for model loading, dataset, etc. ---
    # We re-declare the essential base args to avoid dependency on train_style's parser
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--use_eeg", action="store_true")
    parser.add_argument("--eeg_encoder_type", type=str, default="full", choices=["full", "simple"])
    parser.add_argument("--eeg_adapter_type", type=str, default="dual", choices=["dual", "single"])
    parser.add_argument("--instance_prompt", type=str, default="eeg style transfer")
    parser.add_argument("--output_dir", type=str, default="./output_stage1")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--cond_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--rank", type=int, nargs="+", default=[128])
    parser.add_argument("--lora_alpha", type=int, nargs="+", default=[128])
    parser.add_argument("--lora_num", type=int, default=1)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--eeg_dataset_path", type=str, default="./1108_04valstyle/train_multi.pt")
    parser.add_argument("--original_pkl_path", type=str, default=None)
    parser.add_argument("--transformed_pkl_path", type=str, default=None)
    parser.add_argument("--eeg_mean_path", type=str, default=None)
    parser.add_argument("--eeg_std_path", type=str, default=None)

    # Stage-1 pass-through args (used when --stage=1 or --stage=both)
    parser.add_argument("--max_train_steps", type=int, default=12000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--weighting_scheme", type=str, default="none")

    args = parser.parse_args()
    return args


# ============================================================================
#  Flow-GRPO Helpers
# ============================================================================

def flow_sde_step_with_logprob(
    scheduler,
    model_output: torch.Tensor,
    timestep: torch.Tensor,
    sample: torch.Tensor,
    noise_level: float = 0.7,
    prev_sample: torch.Tensor = None,
):
    """
    FlowMatch-Euler SDE step with transition log-probability.

    This is adapted from Flow-GRPO and operates directly on packed FLUX latents.
    """
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    timestep = timestep.reshape(-1)
    step_index = [scheduler.index_for_timestep(t) for t in timestep]
    prev_step_index = [step + 1 for step in step_index]

    sigma = scheduler.sigmas[step_index].to(device=sample.device, dtype=sample.dtype)
    sigma_prev = scheduler.sigmas[prev_step_index].to(device=sample.device, dtype=sample.dtype)
    sigma = sigma.view(-1, *([1] * (sample.ndim - 1)))
    sigma_prev = sigma_prev.view(-1, *([1] * (sample.ndim - 1)))
    sigma_max = float(scheduler.sigmas[1].item())
    sigma_denom = torch.where(sigma == 1, torch.full_like(sigma, sigma_max), sigma)
    dt = sigma_prev - sigma

    std_dev_t = torch.sqrt(sigma / (1 - sigma_denom)) * noise_level
    prev_sample_mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )

    if prev_sample is None:
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-dt) * torch.randn_like(model_output)

    variance = (std_dev_t * torch.sqrt(-dt)) ** 2
    variance = torch.clamp(variance, min=1e-6)
    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2) / (2 * variance)
        - torch.log(std_dev_t * torch.sqrt(-dt))
        - torch.log(torch.sqrt(torch.as_tensor(2 * math.pi, device=sample.device, dtype=sample.dtype)))
    )
    log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
    return prev_sample, log_prob, prev_sample_mean, std_dev_t


def encode_eeg_conditioning(eeg_values, eegencoder, eeg_adapter, device, weight_dtype):
    eeg_device = next(eegencoder.parameters()).device
    eeg_dtype = next(eegencoder.parameters()).dtype
    eeg_values = eeg_values.to(device=eeg_device, dtype=eeg_dtype)
    eeg_latent = eegencoder(eeg_values).to(device=device, dtype=weight_dtype)
    prompt_embeds, pooled_prompt_embeds, text_ids = eeg_adapter_decode(eeg_latent, eeg_adapter)
    prompt_embeds = prompt_embeds.to(device=device, dtype=weight_dtype)
    pooled_prompt_embeds = pooled_prompt_embeds.to(device=device, dtype=weight_dtype)
    text_ids = text_ids.to(device=device, dtype=weight_dtype)
    return eeg_latent, prompt_embeds, pooled_prompt_embeds, text_ids


def build_flow_grpo_conditioning(cond_model_input, eeg_latent, group_size, device, dtype, offset=64):
    cond_group = cond_model_input.repeat_interleave(group_size, dim=0)
    eeg_group = eeg_latent.repeat_interleave(group_size, dim=0)

    packed_cond = FluxKontextPipeline._pack_latents(
        cond_group,
        cond_group.shape[0],
        cond_group.shape[1],
        cond_group.shape[2],
        cond_group.shape[3],
    )
    packed_eeg = FluxKontextPipeline._pack_latents(
        eeg_group,
        eeg_group.shape[0],
        eeg_group.shape[1],
        eeg_group.shape[2],
        eeg_group.shape[3],
    )

    base_ids = FluxKontextPipeline._prepare_latent_image_ids(
        cond_group.shape[0], cond_group.shape[2] // 2, cond_group.shape[3] // 2, device, dtype
    )
    cond_ids = FluxKontextPipeline._prepare_latent_image_ids(
        cond_group.shape[0], cond_group.shape[2] // 2, cond_group.shape[3] // 2, device, dtype
    )
    cond_ids[..., 0] = 1
    eeg_ids = FluxKontextPipeline._prepare_latent_image_ids(
        eeg_group.shape[0], eeg_group.shape[2] // 2, eeg_group.shape[3] // 2, device, dtype
    )
    eeg_ids[:, 1] += offset
    img_ids = torch.cat([base_ids, cond_ids, eeg_ids], dim=-2)
    return packed_cond, packed_eeg, img_ids


def repeat_prompt_group(prompt_embeds, pooled_prompt_embeds, group_size):
    return (
        prompt_embeds.repeat_interleave(group_size, dim=0),
        pooled_prompt_embeds.repeat_interleave(group_size, dim=0),
    )


def build_guidance(batch_size, has_guidance, device, scale):
    if not has_guidance:
        return None
    return torch.full((batch_size,), scale, device=device, dtype=torch.float32)


@torch.no_grad()
def rollout_with_flow_grpo(
    transformer,
    scheduler,
    latents,
    image_latents,
    prompt_embeds,
    pooled_prompt_embeds,
    txt_ids,
    img_ids,
    cond_hidden_states,
    guidance,
    num_inference_steps,
    noise_level,
):
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
        sigmas = None

    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        scheduler,
        num_inference_steps,
        latents.device,
        sigmas=sigmas,
        mu=mu,
    )
    scheduler.set_begin_index(0)

    rollout_latents = [latents]
    rollout_log_probs = []
    for t in timesteps:
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        hidden_states = latents if image_latents is None else torch.cat([latents, image_latents], dim=1)
        model_pred = transformer(
            hidden_states=hidden_states,
            cond_hidden_states=cond_hidden_states,
            timestep=timestep / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        if image_latents is not None:
            model_pred = model_pred[:, : latents.shape[1]]

        latents, log_prob, _, _ = flow_sde_step_with_logprob(
            scheduler,
            model_pred,
            t.unsqueeze(0).repeat(latents.shape[0]),
            latents,
            noise_level=noise_level,
        )
        rollout_latents.append(latents)
        rollout_log_probs.append(log_prob)

    rollout_latents = torch.stack(rollout_latents, dim=1)
    rollout_log_probs = torch.stack(rollout_log_probs, dim=1)
    timesteps = timesteps.unsqueeze(0).repeat(latents.shape[0], 1).to(device=latents.device, dtype=latents.dtype)
    return rollout_latents, rollout_log_probs, timesteps


def compute_step_logprob(
    transformer,
    scheduler,
    latents,
    next_latents,
    timesteps,
    image_latents,
    prompt_embeds,
    pooled_prompt_embeds,
    txt_ids,
    img_ids,
    cond_hidden_states,
    guidance,
    noise_level,
):
    hidden_states = latents if image_latents is None else torch.cat([latents, image_latents], dim=1)
    model_pred = transformer(
        hidden_states=hidden_states,
        cond_hidden_states=cond_hidden_states,
        timestep=timesteps / 1000,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=txt_ids,
        img_ids=img_ids,
        return_dict=False,
    )[0]
    if image_latents is not None:
        model_pred = model_pred[:, : latents.shape[1]]

    return flow_sde_step_with_logprob(
        scheduler,
        model_pred,
        timesteps,
        latents,
        noise_level=noise_level,
        prev_sample=next_latents,
    )


def compute_flow_grpo_step_loss(log_prob, old_log_prob, advantages, clip_range):
    ratio = torch.exp(torch.clamp(log_prob - old_log_prob, -5.0, 5.0))
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    policy_loss = torch.maximum(unclipped, clipped).mean()
    stats = {
        "policy_loss": policy_loss.detach(),
        "approx_kl": (0.5 * (log_prob - old_log_prob).pow(2).mean()).detach(),
        "clipfrac": ((torch.abs(ratio - 1.0) > clip_range).float().mean()).detach(),
        "clipfrac_gt_one": ((ratio - 1.0 > clip_range).float().mean()).detach(),
        "clipfrac_lt_one": ((1.0 - ratio > clip_range).float().mean()).detach(),
        "ratio_mean": ratio.mean().detach(),
        "ratio_std": ratio.std(unbiased=False).detach(),
    }
    return policy_loss, stats


# ============================================================================
#  Reward Functions
# ============================================================================

class CLIPDINOReward(nn.Module):
    """
    Combined CLIP + DINO similarity reward.
    Compares generated images against ground-truth target images.

    Point scores are then converted to pairwise win rates for Pref-GRPO.
    """

    def __init__(self, clip_weight=0.5, dino_weight=0.5, device="cuda"):
        super().__init__()
        self.clip_weight = clip_weight
        self.dino_weight = dino_weight
        self.device = device
        self._clip_model = None
        self._clip_processor = None
        self._dino_model = None
        self._dino_processor = None

    def _load_clip(self):
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor
            self._clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-large-patch14"
            ).eval().to(self.device)
            self._clip_processor = CLIPProcessor.from_pretrained(
                "openai/clip-vit-large-patch14"
            )
            self._clip_model.requires_grad_(False)

    def _load_dino(self):
        if self._dino_model is None:
            self._dino_model = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitl14"
            ).eval().to(self.device)
            self._dino_model.requires_grad_(False)
            from torchvision import transforms
            self._dino_processor = transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

    @torch.no_grad()
    def compute_clip_sim(self, images_a, images_b):
        """Compute CLIP-I similarity between two batches of images (tensors [B,3,H,W] in [0,1])."""
        self._load_clip()
        # Process images
        def get_features(imgs):
            # imgs: [B, 3, H, W] in [0, 1]
            from torchvision.transforms.functional import resize
            imgs_resized = torch.stack([
                resize(img, [224, 224]) for img in imgs
            ])
            # Normalize for CLIP
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=imgs.device).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=imgs.device).view(1, 3, 1, 1)
            imgs_norm = (imgs_resized - mean) / std
            feats = self._clip_model.get_image_features(pixel_values=imgs_norm)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats

        feats_a = get_features(images_a)
        feats_b = get_features(images_b)
        return (feats_a * feats_b).sum(dim=-1)  # [B] cosine similarity

    @torch.no_grad()
    def compute_dino_sim(self, images_a, images_b):
        """Compute DINOv2 similarity between two batches of images."""
        self._load_dino()

        def get_features(imgs):
            imgs_processed = self._dino_processor(imgs)
            feats = self._dino_model(imgs_processed)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats

        feats_a = get_features(images_a)
        feats_b = get_features(images_b)
        return (feats_a * feats_b).sum(dim=-1)

    @torch.no_grad()
    def score(self, generated_images, gt_images):
        """
        Compute combined reward score for generated vs ground-truth images.

        Args:
            generated_images: [B, 3, H, W] in [0, 1]
            gt_images: [B, 3, H, W] in [0, 1]

        Returns:
            scores: [B] reward scores
        """
        clip_sim = self.compute_clip_sim(generated_images, gt_images)
        dino_sim = self.compute_dino_sim(generated_images, gt_images)
        return self.clip_weight * clip_sim + self.dino_weight * dino_sim


def compute_winrates(scores):
    """
    Convert point scores to pairwise win rates (Eq. 9 in paper).

    For each image i:
        w_i = (1 / (G-1)) * Σ_{j≠i} 𝟙(score_i > score_j)

    Args:
        scores: [G] tensor of point scores
    Returns:
        win_rates: [G] tensor of win rates in [0, 1]
    """
    G = scores.shape[0]
    if G <= 1:
        return torch.ones_like(scores) * 0.5

    # Pairwise comparison matrix: compare[i,j] = 1 if scores[i] > scores[j]
    compare = (scores.unsqueeze(1) > scores.unsqueeze(0)).float()  # [G, G]
    # Zero out diagonal
    mask = 1.0 - torch.eye(G, device=scores.device)
    compare = compare * mask
    # Win rate = average of wins
    win_rates = compare.sum(dim=1) / (G - 1)
    return win_rates


def compute_advantages(win_rates):
    """
    Group advantage normalization (Eq. 10 in paper).

    A_i = (w_i - mean(w)) / std(w)

    Args:
        win_rates: [G] tensor
    Returns:
        advantages: [G] tensor (standardized)
    """
    mean = win_rates.mean()
    std = win_rates.std()
    if std < 1e-8:
        # All win rates are equal → zero advantage (avoid illusory advantage)
        return torch.zeros_like(win_rates)
    return (win_rates - mean) / std


# ============================================================================
#  Model Loading Utilities
# ============================================================================

def load_all_models(args, device, weight_dtype):
    """Load transformer, VAE, EEG encoder, EEG adapter from pretrained."""
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae",
        revision=args.revision, variant=args.variant,
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer",
        revision=args.revision, variant=args.variant,
    )

    if args.eeg_encoder_type == "simple":
        eegencoder = SimpleEEGEncoder(device=device, dtype=torch.float32)
    else:
        eegencoder = EEGEncoder(device=device, dtype=torch.float32)

    if args.eeg_adapter_type == "single":
        eeg_adapter = SingleEEGAdapter()
    else:
        eeg_adapter = DualEEGAdapter()

    return transformer, vae, eegencoder, eeg_adapter


def setup_lora(transformer, args, device, weight_dtype, checkpoint_path=None):
    """Set up LoRA attention processors on transformer, optionally loading from checkpoint."""
    if checkpoint_path is not None:
        checkpoint = load_checkpoint(checkpoint_path)
    else:
        checkpoint = None

    lora_attn_procs = {}
    double_blocks_idx = list(range(19))
    single_blocks_idx = list(range(38))
    number = args.lora_num

    for name, attn_processor in transformer.attn_processors.items():
        match = re.search(r'\.(\d+)\.', name)
        if match:
            layer_index = int(match.group(1))

        if name.startswith("transformer_blocks") and layer_index in double_blocks_idx:
            lora_attn_procs[name] = MultiDoubleStreamBlockLoraProcessor(
                dim=3072, ranks=args.rank, network_alphas=args.lora_alpha,
                lora_weights=[1 for _ in range(number)],
                device=device, dtype=weight_dtype,
                cond_width=args.cond_size, cond_height=args.cond_size,
                n_loras=number,
            )
            if checkpoint is not None:
                _load_lora_weights_double(lora_attn_procs[name], name, checkpoint, number)

        elif name.startswith("single_transformer_blocks") and layer_index in single_blocks_idx:
            lora_attn_procs[name] = MultiSingleStreamBlockLoraProcessor(
                dim=3072, ranks=args.rank, network_alphas=args.lora_alpha,
                lora_weights=[1 for _ in range(number)],
                device=device, dtype=weight_dtype,
                cond_width=args.cond_size, cond_height=args.cond_size,
                n_loras=number,
            )
            if checkpoint is not None:
                _load_lora_weights_single(lora_attn_procs[name], name, checkpoint, number)
        else:
            lora_attn_procs[name] = attn_processor

    transformer.set_attn_processor(lora_attn_procs)
    return transformer


def _load_lora_weights_double(proc, name, checkpoint, number):
    """Load LoRA weights for double stream block from checkpoint dict."""
    for n in range(number):
        for part in ["q_loras", "k_loras", "v_loras", "proj_loras"]:
            for w in ["down.weight", "up.weight"]:
                key = f"{name}.{part}.{n}.{w}"
                if key in checkpoint:
                    getattr(proc, part)[n].__dict__  # ensure exists
                    parts = w.split(".")
                    attr = getattr(getattr(proc, part)[n], parts[0])
                    attr.weight.data = checkpoint[key]


def _load_lora_weights_single(proc, name, checkpoint, number):
    """Load LoRA weights for single stream block from checkpoint dict."""
    for n in range(number):
        for part in ["q_loras", "k_loras", "v_loras"]:
            for w in ["down.weight", "up.weight"]:
                key = f"{name}.{part}.{n}.{w}"
                if key in checkpoint:
                    parts = w.split(".")
                    attr = getattr(getattr(proc, part)[n], parts[0])
                    attr.weight.data = checkpoint[key]


def load_stage1_checkpoint(transformer, eegencoder, eeg_adapter, ckpt_dir):
    """Load stage-1 trained weights into models."""
    lora_path = os.path.join(ckpt_dir, "lora.safetensors")
    enc_path = os.path.join(ckpt_dir, "eeg_encoder_weights.pt")
    adp_path = os.path.join(ckpt_dir, "eeg_adapter_weights.pt")

    if os.path.exists(enc_path):
        eegencoder.load_state_dict(torch.load(enc_path, map_location="cpu"))
        logger.info(f"Loaded EEG encoder from {enc_path}")

    if os.path.exists(adp_path):
        eeg_adapter.load_state_dict(torch.load(adp_path, map_location="cpu"))
        logger.info(f"Loaded EEG adapter from {adp_path}")

    return lora_path  # Return path for LoRA loading in setup_lora


# ============================================================================
#  Latent ↔ Image Conversion
# ============================================================================

@torch.no_grad()
def decode_latents_to_images(vae, latents, vae_shift, vae_scale):
    """Decode VAE latents to pixel-space images [B, 3, H, W] in [0, 1]."""
    latents = latents / vae_scale + vae_shift
    images = vae.decode(latents, return_dict=False)[0]
    images = (images / 2 + 0.5).clamp(0, 1)
    return images


# ============================================================================
#  Stage 2: Flow-GRPO Training Loop
# ============================================================================

def train_stage2_grpo(args):
    """
    Stage 2: EEG-conditioned Flow-GRPO fine-tuning.

    Relative to the previous Pref-GRPO implementation, this stage now follows the
    Flow-GRPO training pattern:
    1. rollout a stochastic flow-matching trajectory and save per-step latents/log-probs
    2. score the final images inside each group to get preference-derived advantages
    3. replay the saved trajectory timestep-by-timestep with clipped GRPO updates
    4. regularize against the frozen stage-1 policy using a per-step reference KL
    """
    logger.info("=" * 60)
    logger.info("  Stage 2: Flow-GRPO Training")
    logger.info("=" * 60)

    assert args.stage1_ckpt is not None, \
        "Must provide --stage1_ckpt for stage 2 training"
    if not os.path.isdir(args.stage1_ckpt):
        raise FileNotFoundError(f"Stage-1/GRPO checkpoint directory not found: {args.stage1_ckpt}")
    validate_checkpoint_compatibility(args, args.stage1_ckpt)

    # --- Setup ---
    logging_dir = Path(args.grpo_output_dir, args.logging_dir)
    accelerator_config = ProjectConfiguration(
        project_dir=args.grpo_output_dir, logging_dir=logging_dir
    )
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grpo_gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_config,
        kwargs_handlers=[kwargs],
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    if args.seed is not None:
        set_seed(args.seed)

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # --- Load models ---
    transformer, vae, eegencoder, eeg_adapter = load_all_models(
        args, accelerator.device, weight_dtype
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )

    # Load stage-1 checkpoint
    lora_path = load_stage1_checkpoint(
        transformer, eegencoder, eeg_adapter, args.stage1_ckpt
    )
    transformer = setup_lora(
        transformer, args, accelerator.device, weight_dtype,
        checkpoint_path=lora_path,
    )

    # Move to device
    vae.to(accelerator.device, dtype=weight_dtype)
    vae.requires_grad_(False)
    transformer.to(accelerator.device, dtype=weight_dtype)
    eegencoder.to(accelerator.device)
    eeg_adapter.to(accelerator.device)

    # --- Create reference policy (frozen copy) ---
    transformer_ref = copy.deepcopy(transformer)
    transformer_ref.requires_grad_(False)
    transformer_ref.eval()
    eegencoder_ref = copy.deepcopy(eegencoder)
    eegencoder_ref.requires_grad_(False)
    eegencoder_ref.eval()
    eeg_adapter_ref = copy.deepcopy(eeg_adapter)
    eeg_adapter_ref.requires_grad_(False)
    eeg_adapter_ref.eval()

    logger.info("Created frozen reference policy from stage-1 checkpoint")

    # --- Set trainable ---
    transformer.train()
    for n, param in transformer.named_parameters():
        if '_lora' not in n:
            param.requires_grad = False
    eegencoder.requires_grad_(True)
    eeg_adapter.requires_grad_(True)

    trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    trainable_params += sum(p.numel() for p in eegencoder.parameters())
    trainable_params += sum(p.numel() for p in eeg_adapter.parameters())
    logger.info(f"Trainable parameters: {trainable_params / 1e6:.2f}M")

    # --- Optimizer ---
    opt_groups = [
        {"params": [p for p in transformer.parameters() if p.requires_grad], "lr": args.grpo_lr},
        {"params": eegencoder.parameters(), "lr": args.grpo_lr},
        {"params": eeg_adapter.parameters(), "lr": args.grpo_lr},
    ]
    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)

    # --- Dataset ---
    train_dataset = EEGImageToImageDataset(
        packed_dict=args.eeg_dataset_path,
        image_size=args.resolution,
        eeg_transform=None,
        original_dir="./original",
        transformed_dir="./transformed",
        original_pkl_path=args.original_pkl_path,
        transformed_pkl_path=args.transformed_pkl_path,
        center_crop=False,
        random_flip=False,
        fallback_to_available=False,
        use_caption=False,
        default_prompt=args.instance_prompt,
        eeg_mean_path=args.eeg_mean_path,
        eeg_std_path=args.eeg_std_path,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,  # One sample at a time, generate G images per sample
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        collate_fn=lambda exs: collate_fn_eeg(exs, with_prior_preservation=False),
    )

    # --- Prepare with accelerator ---
    transformer, eegencoder, eeg_adapter, optimizer, train_dataloader = accelerator.prepare(
        transformer, eegencoder, eeg_adapter, optimizer, train_dataloader,
    )

    # --- Reward model ---
    reward_fn = CLIPDINOReward(
        clip_weight=args.reward_clip_weight,
        dino_weight=args.reward_dino_weight,
        device=accelerator.device,
    )

    # VAE config
    vae_shift = vae.config.shift_factor
    vae_scale = vae.config.scaling_factor
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    offset = 64

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    has_guidance = unwrap_model(transformer).config.guidance_embeds

    # --- Training loop ---
    if accelerator.is_main_process:
        os.makedirs(args.grpo_output_dir, exist_ok=True)
        accelerator.init_trackers("pref_grpo", config={"grpo_lr": args.grpo_lr})

    global_step = 0
    progress_bar = tqdm(
        range(args.grpo_max_steps),
        desc="GRPO Steps",
        disable=not accelerator.is_local_main_process,
    )

    G = args.group_size  # Number of images per rollout group

    for epoch in range(99999):  # Loop until max_steps
        for step, batch in enumerate(train_dataloader):
            if global_step >= args.grpo_max_steps:
                break

            step_logs = None
            with accelerator.accumulate(transformer, eegencoder, eeg_adapter):
                optimizer.zero_grad()

                # ============================================
                # Step 1: Prepare conditioning latents and frozen rollout state
                # ============================================
                with torch.no_grad():
                    cond_pixel_values = batch["cond_pixel_values"].to(dtype=vae.dtype)
                    cond_model_input = vae.encode(cond_pixel_values).latent_dist.mode()
                    cond_model_input = (cond_model_input - vae_shift) * vae_scale
                    cond_model_input = cond_model_input.to(dtype=weight_dtype)

                    gt_pixel_values = batch["pixel_values"].to(dtype=vae.dtype)
                    gt_images = (gt_pixel_values / 2 + 0.5).clamp(0, 1)

                    eeg_latent_old, prompt_embeds_old, pooled_prompt_embeds_old, text_ids_old = encode_eeg_conditioning(
                        batch["eeg_values"], eegencoder, eeg_adapter, accelerator.device, weight_dtype
                    )
                    eeg_latent_ref, prompt_embeds_ref, pooled_prompt_embeds_ref, text_ids_ref = encode_eeg_conditioning(
                        batch["eeg_values"], eegencoder_ref, eeg_adapter_ref, accelerator.device, weight_dtype
                    )

                B = cond_model_input.shape[0]
                C_lat = cond_model_input.shape[1]
                H_lat = cond_model_input.shape[2]
                W_lat = cond_model_input.shape[3]
                group_batch_size = B * G
                packed_cond_old, packed_eeg_old, img_ids = build_flow_grpo_conditioning(
                    cond_model_input, eeg_latent_old, G, accelerator.device, weight_dtype, offset=offset
                )
                packed_cond_ref, packed_eeg_ref, _ = build_flow_grpo_conditioning(
                    cond_model_input, eeg_latent_ref, G, accelerator.device, weight_dtype, offset=offset
                )
                prompt_group_old, pooled_group_old = repeat_prompt_group(
                    prompt_embeds_old, pooled_prompt_embeds_old, G
                )
                prompt_group_ref, pooled_group_ref = repeat_prompt_group(
                    prompt_embeds_ref, pooled_prompt_embeds_ref, G
                )
                guidance_group = build_guidance(
                    group_batch_size, has_guidance, accelerator.device, args.grpo_guidance_scale
                )
                gt_images_group = gt_images.repeat_interleave(G, dim=0)

                # ============================================
                # Step 2: Rollout and cache per-step latents/log-probs
                # ============================================
                with torch.no_grad():
                    x_T = torch.randn(
                        group_batch_size,
                        C_lat,
                        H_lat,
                        W_lat,
                        device=accelerator.device,
                        dtype=weight_dtype,
                    )
                    packed_x_T = FluxKontextPipeline._pack_latents(
                        x_T, group_batch_size, C_lat, H_lat, W_lat
                    )
                    rollout_latents, rollout_log_probs, rollout_timesteps = rollout_with_flow_grpo(
                        unwrap_model(transformer),
                        scheduler,
                        packed_x_T,
                        packed_cond_old,
                        prompt_group_old,
                        pooled_group_old,
                        text_ids_old,
                        img_ids,
                        packed_eeg_old,
                        guidance_group,
                        args.num_rollout_steps,
                        args.sde_noise_a,
                    )
                    final_latents = rollout_latents[:, -1]
                    final_latents = FluxKontextPipeline._unpack_latents(
                        final_latents,
                        height=H_lat * vae_scale_factor,
                        width=W_lat * vae_scale_factor,
                        vae_scale_factor=vae_scale_factor,
                    )
                    gen_images = decode_latents_to_images(vae, final_latents, vae_shift, vae_scale)
                    scores = reward_fn.score(gen_images, gt_images_group)
                    win_rates = compute_winrates(scores)
                    advantages = compute_advantages(win_rates)
                has_adv_signal = bool((advantages.abs().sum() > 0).item())

                rollout_len = rollout_log_probs.shape[1]
                repeated_advantages = advantages.unsqueeze(1).repeat(1, rollout_len)
                sample = {
                    "latents": rollout_latents[:, :-1],
                    "next_latents": rollout_latents[:, 1:],
                    "log_probs": rollout_log_probs,
                    "timesteps": rollout_timesteps,
                    "advantages": repeated_advantages,
                }

                # ============================================
                # Step 3: Timestep-by-timestep Flow-GRPO replay
                # ============================================
                total_loss = torch.zeros((), device=accelerator.device)
                policy_losses = []
                kl_losses = []
                approx_kls = []
                clipfracs = []
                clipfracs_gt = []
                clipfracs_lt = []
                ratio_means = []
                ratio_stds = []

                if has_adv_signal:
                    for j in range(rollout_len):
                        eeg_latent_cur, prompt_embeds_cur, pooled_prompt_embeds_cur, text_ids_cur = encode_eeg_conditioning(
                            batch["eeg_values"], eegencoder, eeg_adapter, accelerator.device, weight_dtype
                        )
                        packed_cond_cur, packed_eeg_cur, _ = build_flow_grpo_conditioning(
                            cond_model_input, eeg_latent_cur, G, accelerator.device, weight_dtype, offset=offset
                        )
                        prompt_group_cur, pooled_group_cur = repeat_prompt_group(
                            prompt_embeds_cur, pooled_prompt_embeds_cur, G
                        )

                        _, log_prob, prev_sample_mean, std_dev_t = compute_step_logprob(
                            transformer,
                            scheduler,
                            sample["latents"][:, j],
                            sample["next_latents"][:, j],
                            sample["timesteps"][:, j],
                            packed_cond_cur,
                            prompt_group_cur,
                            pooled_group_cur,
                            text_ids_cur,
                            img_ids,
                            packed_eeg_cur,
                            guidance_group,
                            args.sde_noise_a,
                        )

                        advantages_j = torch.clamp(
                            sample["advantages"][:, j], -args.adv_clip_max, args.adv_clip_max
                        )
                        policy_loss, step_stats = compute_flow_grpo_step_loss(
                            log_prob,
                            sample["log_probs"][:, j],
                            advantages_j,
                            args.clip_range,
                        )

                        if args.kl_coef > 0:
                            with torch.no_grad():
                                _, _, prev_sample_mean_ref, _ = compute_step_logprob(
                                    transformer_ref,
                                    scheduler,
                                    sample["latents"][:, j],
                                    sample["next_latents"][:, j],
                                    sample["timesteps"][:, j],
                                    packed_cond_ref,
                                    prompt_group_ref,
                                    pooled_group_ref,
                                    text_ids_ref,
                                    img_ids,
                                    packed_eeg_ref,
                                    guidance_group,
                                    args.sde_noise_a,
                                )
                            reduce_dims = tuple(range(1, prev_sample_mean.ndim))
                            kl_loss = (
                                (prev_sample_mean - prev_sample_mean_ref).pow(2).mean(dim=reduce_dims, keepdim=True)
                                / (2 * std_dev_t.pow(2).clamp(min=1e-6))
                            ).mean()
                        else:
                            kl_loss = torch.zeros((), device=accelerator.device)

                        loss = policy_loss + args.kl_coef * kl_loss
                        total_loss = total_loss + loss.detach() / rollout_len
                        accelerator.backward(loss / rollout_len)

                        policy_losses.append(policy_loss.detach())
                        kl_losses.append(kl_loss.detach())
                        approx_kls.append(step_stats["approx_kl"])
                        clipfracs.append(step_stats["clipfrac"])
                        clipfracs_gt.append(step_stats["clipfrac_gt_one"])
                        clipfracs_lt.append(step_stats["clipfrac_lt_one"])
                        ratio_means.append(step_stats["ratio_mean"])
                        ratio_stds.append(step_stats["ratio_std"])
                else:
                    total_loss = torch.zeros((), device=accelerator.device)

                if accelerator.sync_gradients and has_adv_signal:
                    params_to_clip = itertools.chain(
                        transformer.parameters(),
                        eegencoder.parameters(),
                        eeg_adapter.parameters(),
                    )
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                if has_adv_signal:
                    optimizer.step()
                optimizer.zero_grad()

                def mean_or_zero(values):
                    if not values:
                        return torch.zeros((), device=accelerator.device)
                    return torch.stack(values).mean()

                step_logs = {
                    "grpo_loss": total_loss.detach(),
                    "reward_mean": scores.mean().detach(),
                    "reward_std": scores.std(unbiased=False).detach(),
                    "winrate_std": win_rates.std(unbiased=False).detach(),
                    "skip_update": torch.tensor(
                        0.0 if has_adv_signal else 1.0,
                        device=accelerator.device,
                    ),
                    "grpo/policy_loss": mean_or_zero(policy_losses),
                    "grpo/kl_loss": mean_or_zero(kl_losses),
                    "grpo/approx_kl": mean_or_zero(approx_kls),
                    "grpo/clipfrac": mean_or_zero(clipfracs),
                    "grpo/clipfrac_gt_one": mean_or_zero(clipfracs_gt),
                    "grpo/clipfrac_lt_one": mean_or_zero(clipfracs_lt),
                    "grpo/ratio_mean": mean_or_zero(ratio_means),
                    "grpo/ratio_std": mean_or_zero(ratio_stds),
                    "grpo/advantage_mean": advantages.mean().detach(),
                    "grpo/advantage_std": advantages.std(unbiased=False).detach(),
                }

            # --- Logging ---
            if accelerator.sync_gradients and step_logs is not None:
                global_step += 1
                progress_bar.update(1)
                logs = {
                    key: accelerator.reduce(value, reduction="mean").item()
                    for key, value in step_logs.items()
                }
                progress_bar.set_postfix(
                    loss=f"{logs['grpo_loss']:.4f}",
                    reward=f"{logs['reward_mean']:.4f}",
                )
                accelerator.log(logs, step=global_step)

                # --- Save checkpoint ---
                if accelerator.is_main_process and global_step % args.grpo_save_steps == 0:
                    save_path = os.path.join(args.grpo_output_dir, f"grpo-checkpoint-{global_step}")
                    os.makedirs(save_path, exist_ok=True)

                    unwrapped = accelerator.unwrap_model(transformer).state_dict()
                    lora_sd = {k: unwrapped[k] for k in unwrapped if '_lora' in k}
                    save_file(lora_sd, os.path.join(save_path, "lora.safetensors"))

                    torch.save(
                        unwrap_model(eegencoder).state_dict(),
                        os.path.join(save_path, "eeg_encoder_weights.pt"),
                    )
                    torch.save(
                        unwrap_model(eeg_adapter).state_dict(),
                        os.path.join(save_path, "eeg_adapter_weights.pt"),
                    )
                    save_checkpoint_signature(save_path, args, stage="grpo")
                    logger.info(f"Saved GRPO checkpoint to {save_path}")

            if global_step >= args.grpo_max_steps:
                break

        if global_step >= args.grpo_max_steps:
            break

    accelerator.wait_for_everyone()
    accelerator.end_training()
    logger.info("Stage 2 (Pref-GRPO) training complete!")


# ============================================================================
#  Main Entry Point
# ============================================================================

def find_latest_checkpoint(output_dir):
    """Find the latest checkpoint directory in output_dir."""
    if not os.path.exists(output_dir):
        return None
    valid_prefixes = ("checkpoint-", "grpo-checkpoint-")
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith(valid_prefixes)]
    if not checkpoints:
        return None
    checkpoints = sorted(checkpoints, key=lambda x: int(x.rsplit("-", 1)[1]))
    return os.path.join(output_dir, checkpoints[-1])


def main():
    args = parse_grpo_args()

    if args.stage in ("1", "both"):
        logger.info("=" * 60)
        logger.info("  Stage 1: Supervised Flow Matching Training")
        logger.info("  (delegating to train_style.py)")
        logger.info("=" * 60)

        # Build stage-1 command-line args for train_style.parse_args
        stage1_argv = [
            "--pretrained_model_name_or_path", args.pretrained_model_name_or_path,
            "--output_dir", args.output_dir,
            "--instance_prompt", args.instance_prompt,
            "--resolution", str(args.resolution),
            "--cond_size", str(args.cond_size),
            "--train_batch_size", str(args.train_batch_size),
            "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
            "--max_train_steps", str(args.max_train_steps),
            "--learning_rate", str(args.learning_rate),
            "--lr_scheduler", args.lr_scheduler,
            "--lr_warmup_steps", str(args.lr_warmup_steps),
            "--checkpointing_steps", str(args.checkpointing_steps),
            "--mixed_precision", args.mixed_precision or "bf16",
            "--report_to", args.report_to,
            "--weighting_scheme", args.weighting_scheme,
            "--eeg_encoder_type", args.eeg_encoder_type,
            "--eeg_adapter_type", args.eeg_adapter_type,
            "--guidance_scale", str(args.guidance_scale),
            "--max_sequence_length", str(args.max_sequence_length),
            "--eeg_dataset_path", args.eeg_dataset_path,
            "--rank",
        ] + [str(r) for r in args.rank] + [
            "--lora_alpha",
        ] + [str(a) for a in args.lora_alpha] + [
            "--lora_num", str(args.lora_num),
        ]
        if args.original_pkl_path:
            stage1_argv.extend(["--original_pkl_path", args.original_pkl_path])
        if args.transformed_pkl_path:
            stage1_argv.extend(["--transformed_pkl_path", args.transformed_pkl_path])
        if args.eeg_mean_path:
            stage1_argv.extend(["--eeg_mean_path", args.eeg_mean_path])
        if args.eeg_std_path:
            stage1_argv.extend(["--eeg_std_path", args.eeg_std_path])
        if args.use_eeg:
            stage1_argv.append("--use_eeg")
        if args.allow_tf32:
            stage1_argv.append("--allow_tf32")
        if args.gradient_checkpointing:
            stage1_argv.append("--gradient_checkpointing")
        if args.seed is not None:
            stage1_argv.extend(["--seed", str(args.seed)])
        if args.revision:
            stage1_argv.extend(["--revision", args.revision])
        if args.variant:
            stage1_argv.extend(["--variant", args.variant])

        stage1_args = parse_base_args(stage1_argv)
        train_stage1_main(stage1_args)

        logger.info("Stage 1 training complete!")

    if args.stage in ("2", "both"):
        # Auto-detect stage-1 checkpoint if not specified
        if args.stage1_ckpt is None and args.stage == "both":
            args.stage1_ckpt = find_latest_checkpoint(args.output_dir)
            logger.info(f"Auto-detected stage-1 checkpoint: {args.stage1_ckpt}")

        train_stage2_grpo(args)


if __name__ == "__main__":
    main()
