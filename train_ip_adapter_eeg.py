#!/usr/bin/env python
# coding=utf-8
import argparse
import copy
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from Encoder import EEGEncoder, SimpleEEGEncoder
from loongx_adapter import DualEEGAdapter
from ip_adapter_baseline_utils import (
    enable_ip_adapter,
    get_ip_adapter_state,
    ip_adapter_parameters,
    pack_latents,
    prepare_latent_image_ids,
    unpack_latents,
)
from diffusers.models import FluxTransformer2DModel


class EEGImageToImageDataset(Dataset):
    """
    EEG + original -> transformed (style) dataset.
    """

    def __init__(
        self,
        packed_dict: str,
        image_size: int = 512,
        original_pkl: str = "original.pkl",
        transformed_pkl: str = "transformed.pkl",
        eeg_mean_path: str = "eeg_mean.npy",
        eeg_std_path: str = "eeg_std.npy",
        center_crop: bool = False,
        random_flip: bool = False,
        use_caption: bool = False,
        default_prompt: str = "",
        eeg_norm: bool = True,
        eeg_norm_type: str = "global",
    ):
        if isinstance(packed_dict, str):
            packed_dict = torch.load(packed_dict, map_location="cpu")
        assert "dataset" in packed_dict, "packed_dict must contain key 'dataset'"
        self.items = packed_dict["dataset"]

        self.size = (image_size, image_size)
        self.image_transform_t = self._build_default_transform(self.size, center_crop, random_flip)
        self.image_transform_o = self._build_default_transform(512, center_crop, random_flip)

        self.eeg_norm = eeg_norm
        self.eeg_norm_type = eeg_norm_type
        if self.eeg_norm and self.eeg_norm_type == "global":
            self.eeg_mean = np.load(eeg_mean_path)
            self.eeg_std = np.load(eeg_std_path)

        self.use_caption = use_caption
        self.default_prompt = default_prompt

        self.orig: Dict[str, Any] = torch.load(original_pkl) if original_pkl.endswith(".pt") else None
        if self.orig is None:
            import pickle
            self.orig = pickle.load(open(original_pkl, "rb"))

        self.tran: Dict[str, Any] = torch.load(transformed_pkl) if transformed_pkl.endswith(".pt") else None
        if self.tran is None:
            import pickle
            self.tran = pickle.load(open(transformed_pkl, "rb"))

        print(f"[INFO] loaded originals={len(self.orig)} transformed={len(self.tran)}")

    def _build_default_transform(self, size, center_crop=False, random_flip=True):
        ops = [transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR)]
        ops.append(transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size))
        if random_flip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.extend([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
        return transforms.Compose(ops)

    def _normalize_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        if not self.eeg_norm:
            return eeg
        if self.eeg_norm_type == "global":
            return (eeg - self.eeg_mean) / self.eeg_std
        return eeg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        eeg = item["eeg"]
        eeg = self._normalize_eeg(eeg)

        stem = str(item.get("name", idx))
        img_o = self.orig.get(stem, None)
        img_t = self.tran.get(stem, None)
        if img_o is None or img_t is None:
            raise FileNotFoundError(f"Image '{stem}' not found in original/transformed.")

        img_o = self.image_transform_o(img_o)
        img_t = self.image_transform_t(img_t)

        prompt = item.get("caption", None) if self.use_caption else None
        if prompt is None:
            prompt = self.default_prompt

        return {
            "eeg_values": eeg,
            "pixel_values": img_t,
            "cond_pixel_values": img_o,
            "prompts": prompt,
            "label": stem,
        }


def collate_fn_eeg(examples):
    pixel_values = torch.stack([ex["pixel_values"] for ex in examples]).float()
    cond_pixel_values = torch.stack([ex["cond_pixel_values"] for ex in examples]).float()
    eeg_values = torch.stack([ex["eeg_values"] for ex in examples]).float()
    prompts = [ex["prompts"] for ex in examples]
    return {
        "pixel_values": pixel_values,
        "cond_pixel_values": cond_pixel_values,
        "eeg_values": eeg_values,
        "prompts": prompts,
    }


def encode_prompt(
    tokenizer_one: CLIPTokenizer,
    tokenizer_two: T5TokenizerFast,
    text_encoder_one: CLIPTextModel,
    text_encoder_two: T5EncoderModel,
    prompt: str,
    device: torch.device,
    max_sequence_length: int = 512,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt

    text_inputs = tokenizer_one(
        prompt,
        padding="max_length",
        max_length=tokenizer_one.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    clip_ids = text_inputs.input_ids.to(device)
    pooled = text_encoder_one(clip_ids, output_hidden_states=False).pooler_output

    t5_inputs = tokenizer_two(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )
    t5_ids = t5_inputs.input_ids.to(device)
    prompt_embeds = text_encoder_two(t5_ids, output_hidden_states=False)[0]

    dtype = text_encoder_one.dtype
    pooled = pooled.to(dtype=dtype, device=device)
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=dtype)
    return prompt_embeds, pooled, text_ids


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./ip_adapter_eeg_baseline")
    parser.add_argument("--packed_dataset", type=str, required=True)
    parser.add_argument("--original_pkl", type=str, default="original.pkl")
    parser.add_argument("--transformed_pkl", type=str, default="transformed.pkl")
    parser.add_argument("--eeg_mean_path", type=str, default="eeg_mean.npy")
    parser.add_argument("--eeg_std_path", type=str, default="eeg_std.npy")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_train_steps", type=int, default=12000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt", type=str, default="Using the provided EEG signals to perform style transfer.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--ip_num_tokens", type=int, default=4)
    parser.add_argument("--ip_image_embed_dim", type=int, default=768)
    parser.add_argument("--ip_scale", type=float, default=1.0)
    parser.add_argument("--use_i2i", action="store_true", help="Use original image as Kontext condition.")
    parser.add_argument("--eeg_encoder_type", type=str, default="full", choices=["full", "simple"])
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=args.mixed_precision)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    tokenizer_one = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    tokenizer_two = T5TokenizerFast.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_2")
    text_encoder_one = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    text_encoder_two = T5EncoderModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder_2")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    transformer = FluxTransformer2DModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="transformer")

    if args.eeg_encoder_type == "simple":
        eeg_encoder = SimpleEEGEncoder(device=accelerator.device, dtype=torch.float32)
    else:
        eeg_encoder = EEGEncoder(device=accelerator.device, dtype=torch.float32)
    eeg_adapter = DualEEGAdapter()

    if args.ip_image_embed_dim != 768:
        raise ValueError(
            f"--ip_image_embed_dim must be 768 to match DualEEGAdapter output, got {args.ip_image_embed_dim}."
        )

    # Freeze base models
    vae.requires_grad_(False)
    transformer.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)

    # Enable IP-Adapter modules
    enable_ip_adapter(
        transformer,
        image_embed_dim=args.ip_image_embed_dim,
        num_tokens=args.ip_num_tokens,
        scale=args.ip_scale,
        device=accelerator.device,
        dtype=weight_dtype,
    )
    transformer.to(accelerator.device, dtype=weight_dtype)

    # Trainable params
    trainable_params = ip_adapter_parameters(transformer)
    trainable_params += list(eeg_encoder.parameters())
    trainable_params += list(eeg_adapter.parameters())
    for p in trainable_params:
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate)

    dataset = EEGImageToImageDataset(
        packed_dict=args.packed_dataset,
        image_size=args.resolution,
        original_pkl=args.original_pkl,
        transformed_pkl=args.transformed_pkl,
        eeg_mean_path=args.eeg_mean_path,
        eeg_std_path=args.eeg_std_path,
        default_prompt=args.prompt,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn_eeg,
    )

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    transformer, eeg_encoder, eeg_adapter, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, eeg_encoder, eeg_adapter, optimizer, dataloader, lr_scheduler
    )

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)

    text_encoder_one.eval()
    text_encoder_two.eval()
    vae.eval()

    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
        tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two, args.prompt, accelerator.device
    )

    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    has_guidance = transformer.module.config.guidance_embeds if hasattr(transformer, "module") else transformer.config.guidance_embeds

    global_step = 0
    for epoch in range(999999):
        transformer.train()
        eeg_encoder.train()
        eeg_adapter.train()
        for batch in dataloader:
            with accelerator.accumulate([transformer, eeg_encoder, eeg_adapter]):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=vae.dtype)
                cond_pixel_values = batch["cond_pixel_values"].to(accelerator.device, dtype=vae.dtype) if args.use_i2i else None
                eeg_values = batch["eeg_values"].to(accelerator.device, dtype=torch.float32)

                # Encode target and condition images
                model_input = vae.encode(pixel_values).latent_dist.mode()
                model_input = (model_input - vae.config.shift_factor) * vae.config.scaling_factor
                model_input = model_input.to(dtype=weight_dtype)

                cond_model_input = None
                if cond_pixel_values is not None:
                    cond_model_input = vae.encode(cond_pixel_values).latent_dist.mode()
                    cond_model_input = (cond_model_input - vae.config.shift_factor) * vae.config.scaling_factor
                    cond_model_input = cond_model_input.to(dtype=weight_dtype)

                # Prepare latent ids
                latent_ids = prepare_latent_image_ids(
                    model_input.shape[0],
                    model_input.shape[2] // 2,
                    model_input.shape[3] // 2,
                    accelerator.device,
                    weight_dtype,
                )
                if cond_model_input is not None:
                    cond_latent_ids = prepare_latent_image_ids(
                        cond_model_input.shape[0],
                        cond_model_input.shape[2] // 2,
                        cond_model_input.shape[3] // 2,
                        accelerator.device,
                        weight_dtype,
                    )
                    cond_latent_ids[..., 0] = 1
                    latent_ids = torch.cat([latent_ids, cond_latent_ids], dim=0)

                # Sample noise + timestep
                noise = torch.randn_like(model_input)
                u = compute_density_for_timestep_sampling(
                    weighting_scheme="logit_normal",
                    batch_size=model_input.shape[0],
                    logit_mean=0.0,
                    logit_std=1.0,
                    mode_scale=1.29,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)

                sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=weight_dtype)
                schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
                step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
                sigma = sigmas[step_indices].flatten()
                while len(sigma.shape) < model_input.ndim:
                    sigma = sigma.unsqueeze(-1)

                noisy_model_input = (1.0 - sigma) * model_input + sigma * noise

                # Pack latents
                packed_noisy = pack_latents(
                    noisy_model_input,
                    batch_size=model_input.shape[0],
                    num_channels_latents=model_input.shape[1],
                    height=model_input.shape[2],
                    width=model_input.shape[3],
                )
                orig_inp_shape = packed_noisy.shape
                if cond_model_input is not None:
                    packed_cond = pack_latents(
                        cond_model_input,
                        batch_size=cond_model_input.shape[0],
                        num_channels_latents=cond_model_input.shape[1],
                        height=cond_model_input.shape[2],
                        width=cond_model_input.shape[3],
                    )
                    packed_noisy = torch.cat([packed_noisy, packed_cond], dim=1)

                # EEG -> image embeds for IP-Adapter
                eeg_latent = eeg_encoder(eeg_values)
                image_embeds = eeg_adapter(eeg_latent, output_type="global").to(dtype=weight_dtype)
                ip_adapter_image_embeds = [image_embeds.unsqueeze(1)]

                guidance = None
                if has_guidance:
                    guidance = torch.tensor([args.guidance_scale], device=accelerator.device, dtype=weight_dtype)
                    guidance = guidance.expand(model_input.shape[0])

                batch_size = model_input.shape[0]
                if prompt_embeds.shape[0] == 1 and batch_size > 1:
                    prompt_embeds_b = prompt_embeds.repeat(batch_size, 1, 1)
                    pooled_prompt_embeds_b = pooled_prompt_embeds.repeat(batch_size, 1)
                else:
                    prompt_embeds_b = prompt_embeds
                    pooled_prompt_embeds_b = pooled_prompt_embeds

                model_pred = transformer(
                    hidden_states=packed_noisy,
                    timestep=timesteps / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds_b,
                    encoder_hidden_states=prompt_embeds_b,
                    txt_ids=text_ids,
                    img_ids=latent_ids,
                    joint_attention_kwargs={"ip_adapter_image_embeds": ip_adapter_image_embeds},
                    return_dict=False,
                )[0]
                if cond_model_input is not None:
                    model_pred = model_pred[:, : orig_inp_shape[1]]

                model_pred = unpack_latents(
                    model_pred,
                    height=model_input.shape[2] * vae_scale_factor,
                    width=model_input.shape[3] * vae_scale_factor,
                    vae_scale_factor=vae_scale_factor,
                )

                weighting = compute_loss_weighting_for_sd3(weighting_scheme="logit_normal", sigmas=sigma)
                target = noise - model_input
                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                ).mean()

                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            if accelerator.is_main_process and global_step % args.save_every == 0:
                save_path = Path(args.output_dir) / f"checkpoint-{global_step}"
                save_path.mkdir(parents=True, exist_ok=True)
                torch.save(
                    get_ip_adapter_state(
                        accelerator.unwrap_model(transformer),
                        args.ip_num_tokens,
                        args.ip_image_embed_dim,
                        args.ip_scale,
                    ),
                    save_path / "ip_adapter.pt",
                )
                torch.save(accelerator.unwrap_model(eeg_encoder).state_dict(), save_path / "eeg_encoder.pt")
                torch.save(accelerator.unwrap_model(eeg_adapter).state_dict(), save_path / "eeg_adapter.pt")
                print(f"[INFO] saved checkpoint to {save_path}")

            if global_step >= args.max_train_steps:
                return


if __name__ == "__main__":
    main()
