#!/usr/bin/env python
# coding=utf-8
import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diffusers import FluxKontextPipeline

from Encoder import EEGEncoder, SimpleEEGEncoder
from loongx_adapter import DualEEGAdapter, SingleEEGAdapter
from ip_adapter_baseline_utils import load_ip_adapter_state


def _load_pickle_or_pt(path):
    if path.endswith(".pt"):
        return torch.load(path, map_location="cpu")
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--packed_dataset", type=str, required=True)
    parser.add_argument("--original_pkl", type=str, default="original.pkl")
    parser.add_argument("--eeg_mean_path", type=str, default=None)
    parser.add_argument("--eeg_std_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="results/ip_adapter_eeg")
    parser.add_argument("--prompt", type=str, default="Using the provided EEG signals to perform style transfer.")
    parser.add_argument("--use_caption", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--cond_size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--eeg_adapter_type", type=str, default="dual", choices=["dual", "single"])
    parser.add_argument("--eeg_encoder_type", type=str, default="full", choices=["full", "simple"])
    parser.add_argument("--rank", type=int, default=-1, help="Worker rank. If <0, read from env (LOCAL_RANK/RANK) or 0.")
    parser.add_argument(
        "--world_size",
        type=int,
        default=-1,
        help="Total workers. If <1, read from env (WORLD_SIZE) or visible CUDA device count.",
    )
    parser.add_argument("--gpu_id", type=int, default=None, help="CUDA device id to use (overrides auto mapping).")
    return parser.parse_args()


def main():
    args = parse_args()
    # Resolve rank/world_size from args or env for CUDA_VISIBLE_DEVICES-based splitting
    env_rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", None))
    env_world = os.environ.get("WORLD_SIZE", None)
    rank = args.rank if args.rank is not None and args.rank >= 0 else (int(env_rank) if env_rank is not None else 0)

    if args.world_size is not None and args.world_size > 0:
        world_size = args.world_size
    elif env_world is not None:
        world_size = int(env_world)
    else:
        world_size = 1

    if torch.cuda.is_available() and world_size > 0:
        device_count = torch.cuda.device_count()
        if device_count < 1:
            device = torch.device("cpu")
        else:
            if args.gpu_id is not None:
                device = torch.device(f"cuda:{args.gpu_id}")
            else:
                device_index = rank % device_count
                device = torch.device(f"cuda:{device_index}")
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        if args.dtype == "fp16":
            dtype = torch.float16
        elif args.dtype == "bf16":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        dtype = torch.float32

    # Load dataset & original images
    packed = torch.load(args.packed_dataset, map_location="cpu")
    items = packed["dataset"]
    originals = _load_pickle_or_pt(args.original_pkl)

    if args.eeg_mean_path and args.eeg_std_path:
        eeg_mean = np.load(args.eeg_mean_path)
        eeg_std = np.load(args.eeg_std_path)
    else:
        eeg_mean = eeg_std = None

    # Load pipeline
    pipe = FluxKontextPipeline.from_pretrained(args.pretrained_model_name_or_path, torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    # Load IP-Adapter weights into transformer
    ip_state = torch.load(Path(args.checkpoint_dir) / "ip_adapter.pt", map_location="cpu")
    load_ip_adapter_state(pipe.transformer, ip_state, device=device, dtype=dtype)
    pipe.transformer.eval()

    # Load EEG encoder/adapter
    if args.eeg_encoder_type == "simple":
        eeg_encoder = SimpleEEGEncoder(device=device, dtype=torch.float32).to(device)
    else:
        eeg_encoder = EEGEncoder(device=device, dtype=torch.float32).to(device)
    if args.eeg_adapter_type == "single":
        eeg_adapter = SingleEEGAdapter().to(device, dtype=dtype)
    else:
        eeg_adapter = DualEEGAdapter().to(device, dtype=dtype)

    def _strip_module_prefix(state_dict):
        return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state_dict.items()}

    eeg_encoder_sd = torch.load(Path(args.checkpoint_dir) / "eeg_encoder.pt", map_location=device)
    eeg_adapter_sd = torch.load(Path(args.checkpoint_dir) / "eeg_adapter.pt", map_location=device)
    eeg_encoder.load_state_dict(_strip_module_prefix(eeg_encoder_sd), strict=True)
    eeg_adapter.load_state_dict(_strip_module_prefix(eeg_adapter_sd), strict=True)
    eeg_encoder.eval()
    eeg_adapter.eval()

    os.makedirs(args.out_dir, exist_ok=True)

    start = max(args.start, 0)
    end = len(items) if args.end < 0 else min(args.end, len(items))
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if not (0 <= rank < world_size):
        raise ValueError("rank must be in [0, world_size)")

    total = max(end - start, 0)
    per = (total + world_size - 1) // world_size
    start = start + rank * per
    end = min(end, start + per)

    generator = torch.Generator(device=device).manual_seed(args.seed)

    for idx in range(start, end):
        item = items[idx]
        eeg = item["eeg"]
        if eeg_mean is not None and eeg_std is not None:
            eeg = (eeg - eeg_mean) / eeg_std
        eeg = eeg.unsqueeze(0).to(device, dtype=torch.float32)

        name = str(item.get("name", idx))
        prompt = item.get("caption", None) if args.use_caption else None
        if prompt is None:
            prompt = args.prompt

        if name not in originals:
            print(f"[WARN] missing original image for {name}, skip")
            continue
        ori = originals[name]
        if not isinstance(ori, Image.Image):
            try:
                ori = Image.fromarray(ori)
            except Exception:
                print(f"[WARN] invalid original image for {name}, skip")
                continue
        ori = ori.convert("RGB")

        with torch.no_grad():
            eeg_latent = eeg_encoder(eeg)
            image_embeds = eeg_adapter(eeg_latent, output_type="global").to(dtype=dtype)
            ip_adapter_image_embeds = [image_embeds.unsqueeze(1)]

            out = pipe(
                image=ori,
                prompt=prompt,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.steps,
                ip_adapter_image_embeds=ip_adapter_image_embeds,
                generator=generator,
            ).images[0]

        out.save(Path(args.out_dir) / f"{name}.png")
        print(f"[INFO] saved {name}.png")


if __name__ == "__main__":
    main()
