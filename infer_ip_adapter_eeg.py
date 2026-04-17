#!/usr/bin/env python
# coding=utf-8
import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.models import FluxTransformer2DModel
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from Encoder import EEGEncoder, SimpleEEGEncoder
from loongx_adapter import DualEEGAdapter
from ip_adapter_baseline_utils import (
    calculate_shift,
    load_ip_adapter_state,
    pack_latents,
    prepare_latent_image_ids,
    retrieve_timesteps,
    unpack_latents,
)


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


def load_eeg_from_dataset(packed_dataset: str, index: int):
    data = torch.load(packed_dataset, map_location="cpu")
    item = data["dataset"][index]
    return item["eeg"], item.get("name", str(index))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Using the provided EEG signals to perform style transfer.")
    parser.add_argument("--output", type=str, default="ip_adapter_eeg_out.png")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--cond_size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--original_image", type=str, default=None)
    parser.add_argument("--eeg_tensor", type=str, default=None, help="Path to torch-saved EEG tensor.")
    parser.add_argument("--packed_dataset", type=str, default=None, help="Path to packed dataset .pt.")
    parser.add_argument("--index", type=int, default=0, help="Index in packed dataset.")
    parser.add_argument("--eeg_mean_path", type=str, default=None)
    parser.add_argument("--eeg_std_path", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--eeg_encoder_type", type=str, default="full", choices=["full", "simple"])
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if args.dtype == "fp16":
            dtype = torch.float16
        elif args.dtype == "bf16":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        dtype = torch.float32

    tokenizer_one = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    tokenizer_two = T5TokenizerFast.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_2")
    text_encoder_one = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder").to(
        device, dtype=dtype
    )
    text_encoder_two = T5EncoderModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2"
    ).to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae").to(device, dtype=dtype)
    transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer"
    ).to(device, dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )

    text_encoder_one.eval()
    text_encoder_two.eval()
    vae.eval()
    transformer.eval()

    # Load IP-Adapter weights
    ip_state = torch.load(Path(args.checkpoint_dir) / "ip_adapter.pt", map_location="cpu")
    load_ip_adapter_state(transformer, ip_state, device=device, dtype=dtype)
    transformer.eval()

    # Load EEG encoder/adapter
    def _strip_module_prefix(state_dict):
        return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state_dict.items()}

    if args.eeg_encoder_type == "simple":
        eeg_encoder = SimpleEEGEncoder(device=device, dtype=torch.float32).to(device)
    else:
        eeg_encoder = EEGEncoder(device=device, dtype=torch.float32).to(device)
    eeg_adapter = DualEEGAdapter().to(device, dtype=dtype)
    eeg_encoder_sd = torch.load(Path(args.checkpoint_dir) / "eeg_encoder.pt", map_location=device)
    eeg_adapter_sd = torch.load(Path(args.checkpoint_dir) / "eeg_adapter.pt", map_location=device)
    eeg_encoder.load_state_dict(_strip_module_prefix(eeg_encoder_sd), strict=True)
    eeg_adapter.load_state_dict(_strip_module_prefix(eeg_adapter_sd), strict=True)
    eeg_encoder.eval()
    eeg_adapter.eval()

    # EEG input
    if args.eeg_tensor is not None:
        eeg = torch.load(args.eeg_tensor, map_location="cpu")
        sample_name = "eeg"
    elif args.packed_dataset is not None:
        eeg, sample_name = load_eeg_from_dataset(args.packed_dataset, args.index)
    else:
        raise ValueError("Provide either --eeg_tensor or --packed_dataset.")

    if args.eeg_mean_path and args.eeg_std_path:
        eeg_mean = np.load(args.eeg_mean_path)
        eeg_std = np.load(args.eeg_std_path)
        eeg = (eeg - eeg_mean) / eeg_std

    eeg = eeg.unsqueeze(0).to(device, dtype=torch.float32)

    prompt_embeds, pooled_prompt_embeds, text_ids = encode_prompt(
        tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two, args.prompt, device
    )

    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor * 2)

    # Normalize height/width to be compatible with Flux packing
    latent_h = 2 * (int(args.height) // (vae_scale_factor * 2))
    latent_w = 2 * (int(args.width) // (vae_scale_factor * 2))
    pixel_h = latent_h * vae_scale_factor
    pixel_w = latent_w * vae_scale_factor

    # Prepare condition image latents if provided
    image_latents = None
    image_ids = None
    if args.original_image:
        image = Image.open(args.original_image).convert("RGB")
        image = image_processor.resize(image, pixel_h, pixel_w)
        image = image_processor.preprocess(image, pixel_h, pixel_w).to(device, dtype=dtype)
        image_latents = vae.encode(image).latent_dist.mode()
        image_latents = (image_latents - vae.config.shift_factor) * vae.config.scaling_factor
        image_latent_h, image_latent_w = image_latents.shape[2], image_latents.shape[3]

        image_latents = pack_latents(
            image_latents,
            batch_size=1,
            num_channels_latents=image_latents.shape[1],
            height=image_latent_h,
            width=image_latent_w,
        )
        image_ids = prepare_latent_image_ids(
            1,
            image_latent_h // 2,
            image_latent_w // 2,
            device,
            dtype,
        )
        image_ids[..., 0] = 1

    # Prepare initial latents
    height = latent_h
    width = latent_w
    latents = torch.randn(
        (1, transformer.config.in_channels // 4, height, width),
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    )
    latents = pack_latents(latents, 1, transformer.config.in_channels // 4, height, width)

    latent_ids = prepare_latent_image_ids(1, height // 2, width // 2, device, dtype)
    if image_ids is not None:
        latent_ids = torch.cat([latent_ids, image_ids], dim=0)

    # EEG -> IP-Adapter image embeds
    with torch.no_grad():
        eeg_latent = eeg_encoder(eeg)
        image_embeds = eeg_adapter(eeg_latent, output_type="global").to(dtype=dtype)
        ip_adapter_image_embeds = [image_embeds.unsqueeze(1)]

    # Timesteps
    sigmas = np.linspace(1.0, 1 / args.steps, args.steps)
    image_seq_len = latents.shape[1]
    mu = calculate_shift(image_seq_len)
    timesteps, _ = retrieve_timesteps(scheduler, args.steps, device, sigmas=sigmas, mu=mu)

    guidance = None
    if transformer.config.guidance_embeds:
        guidance = torch.full([1], args.guidance_scale, device=device, dtype=torch.float32)

    # Denoising loop
    for t in timesteps:
        latent_model_input = latents
        if image_latents is not None:
            latent_model_input = torch.cat([latents, image_latents], dim=1)

        noise_pred = transformer(
            hidden_states=latent_model_input,
            timestep=t.expand(latents.shape[0]).to(latents.dtype) / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_ids,
            joint_attention_kwargs={"ip_adapter_image_embeds": ip_adapter_image_embeds},
            return_dict=False,
        )[0]

        noise_pred = noise_pred[:, : latents.size(1)]
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = unpack_latents(latents, pixel_h, pixel_w, vae_scale_factor)
    latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
    image = vae.decode(latents, return_dict=False)[0]
    image = image_processor.postprocess(image, output_type="pil")[0]

    os.makedirs(Path(args.output).parent, exist_ok=True)
    image.save(args.output)
    print(f"[INFO] saved to {args.output}")


if __name__ == "__main__":
    main()
