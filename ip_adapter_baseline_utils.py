import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from diffusers.models.embeddings import ImageProjection, MultiIPAdapterImageProjection
from diffusers.models.transformers.transformer_flux import FluxIPAdapterAttnProcessor


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values.")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(scheduler.set_timesteps.__code__.co_varnames)
        if not accepts_timesteps:
            raise ValueError("The current scheduler does not support custom timestep schedules.")
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(scheduler.set_timesteps.__code__.co_varnames)
        if not accept_sigmas:
            raise ValueError("The current scheduler does not support custom sigma schedules.")
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def prepare_latent_image_ids(
    batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    latent_image_ids = torch.zeros(height, width, 3, device=device, dtype=dtype)
    latent_image_ids[..., 1] += torch.arange(height, device=device, dtype=dtype)[:, None]
    latent_image_ids[..., 2] += torch.arange(width, device=device, dtype=dtype)[None, :]
    latent_image_ids = latent_image_ids.reshape(height * width, 3)
    return latent_image_ids


def pack_latents(
    latents: torch.Tensor, batch_size: int, num_channels_latents: int, height: int, width: int
) -> torch.Tensor:
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)
    return latents


def unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
    batch_size, _, channels = latents.shape
    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))
    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(batch_size, channels // 4, height, width)
    return latents


def enable_ip_adapter(
    transformer,
    image_embed_dim: int = 768,
    num_tokens: int = 4,
    scale: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
):
    if device is None or dtype is None:
        first_param = next(transformer.parameters())
        device = device or first_param.device
        dtype = dtype or first_param.dtype

    image_proj = ImageProjection(
        image_embed_dim=image_embed_dim,
        cross_attention_dim=transformer.config.joint_attention_dim,
        num_image_text_embeds=num_tokens,
    ).to(device=device, dtype=dtype)

    transformer.encoder_hid_proj = MultiIPAdapterImageProjection([image_proj]).to(device=device, dtype=dtype)
    transformer.config.encoder_hid_dim_type = "ip_image_proj"

    attn_procs = {}
    for name, proc in transformer.attn_processors.items():
        if name.startswith("single_transformer_blocks"):
            attn_procs[name] = proc.__class__()
        else:
            attn_procs[name] = FluxIPAdapterAttnProcessor(
                hidden_size=transformer.inner_dim,
                cross_attention_dim=transformer.config.joint_attention_dim,
                num_tokens=[num_tokens],
                scale=scale,
                device=device,
                dtype=dtype,
            )

    transformer.set_attn_processor(attn_procs)


def ip_adapter_parameters(transformer) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    if hasattr(transformer, "encoder_hid_proj") and transformer.encoder_hid_proj is not None:
        params += list(transformer.encoder_hid_proj.parameters())
    for proc in transformer.attn_processors.values():
        if isinstance(proc, FluxIPAdapterAttnProcessor):
            params += list(proc.parameters())
    return params


def get_ip_adapter_state(
    transformer, num_tokens: int, image_embed_dim: int, ip_scale: float = 1.0
) -> Dict[str, Dict]:
    attn_state = {
        name: proc.state_dict()
        for name, proc in transformer.attn_processors.items()
        if isinstance(proc, FluxIPAdapterAttnProcessor)
    }
    return {
        "encoder_hid_proj": transformer.encoder_hid_proj.state_dict(),
        "attn_procs": attn_state,
        "num_tokens": num_tokens,
        "image_embed_dim": image_embed_dim,
        "ip_scale": float(ip_scale),
    }


def load_ip_adapter_state(transformer, state: Dict, device: torch.device, dtype: torch.dtype):
    num_tokens = int(state.get("num_tokens", 4))
    image_embed_dim = int(state.get("image_embed_dim", 768))
    ip_scale = float(state.get("ip_scale", 1.0))
    enable_ip_adapter(
        transformer,
        image_embed_dim=image_embed_dim,
        num_tokens=num_tokens,
        scale=ip_scale,
        device=device,
        dtype=dtype,
    )
    transformer.encoder_hid_proj.load_state_dict(state["encoder_hid_proj"], strict=True)
    for name, proc_state in state["attn_procs"].items():
        if name in transformer.attn_processors:
            transformer.attn_processors[name].load_state_dict(proc_state, strict=True)
