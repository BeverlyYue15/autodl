"""
EEG 59 通道重要性热力图（独立脚本）
====================================
只需 EEG Encoder 权重 + 数据集，不需要加载 Flux 管线，不需要原图。

通过梯度归因法计算每个 EEG 通道对 Encoder 输出的贡献度，
生成柱状图 + MNE 头皮拓扑图。

用法：
    python extract_channel_heatmap.py --sample_id 0
    python extract_channel_heatmap.py --sample_id 0 1 2 3
    python extract_channel_heatmap.py --sample_id 0 --top_k 20   # 只显示前20通道
"""

import os
import math
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 无 GUI 环境
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from pathlib import Path
from typing import List, Optional, Tuple

from Encoder import EEGEncoder

# =========================================================================
# 59 通道名称
# =========================================================================
EEG_CHANNEL_NAMES_59 = [
    "Fpz","Fp1","Fp2","AF3","AF4","AF7","AF8","Fz","F1","F2","F3","F4","F5","F6","F7","F8",
    "FCz","FC1","FC2","FC3","FC4","FC5","FC6","FT7","FT8","Cz","C1","C2","C3","C4","C5","C6",
    "T7","T8","CP1","CP2","CP3","CP4","CP5","CP6","TP7","TP8","Pz","P3","P4","P5","P6","P7",
    "P8","POz","PO3","PO4","PO5","PO6","PO7","PO8","Oz","O1","O2",
]


# =========================================================================
# 核心：梯度归因计算通道重要性
# =========================================================================
def compute_channel_importance(
    eeg_raw: torch.Tensor,
    eeg_encoder: torch.nn.Module,
    device: str = "cuda",
) -> np.ndarray:
    """
    梯度归因法：计算 EEG Encoder 输出对每个输入通道的敏感度。

    原理：
        score = ||EEGEncoder(eeg)||^2   （encoder 输出的 L2 范数平方）
        grad = d(score) / d(eeg)         → [59, 1000]
        channel_importance = |grad|.mean(dim=time)  → [59]

    Args:
        eeg_raw: [1, 59, 1000]
        eeg_encoder: 已加载权重的 EEGEncoder
        device: 计算设备

    Returns:
        np.ndarray [59] — 每个通道的重要性（归一化到 [0, 1]）
    """
    eeg_encoder.eval()

    # 开启输入梯度
    eeg = eeg_raw.clone().detach().float().to(device).requires_grad_(True)

    # 前向：EEGEncoder 内部使用 float32
    with torch.enable_grad():
        encoder_out = eeg_encoder(eeg)            # [1, 16, 64, 64]
        encoder_out = encoder_out.float()

        # 目标：encoder 输出的 L2 范数平方（标量）
        score = (encoder_out ** 2).sum()
        score.backward()

    # 提取通道重要性
    grad = eeg.grad[0]                            # [59, 1000]
    # Gradient × Input（比纯梯度更稳定）
    channel_imp = (grad * eeg.detach()[0]).abs().mean(dim=-1)   # [59]
    result = channel_imp.detach().cpu().numpy()

    # 归一化
    if result.max() > 0:
        result = result / result.max()

    # 清理计算图
    eeg_encoder.zero_grad()

    return result


# =========================================================================
# 绘图：柱状图
# =========================================================================
def plot_barplot(
    channel_importance: np.ndarray,
    save_path: str,
    channel_names: Optional[List[str]] = None,
    title: str = "EEG Channel Importance",
    top_k: Optional[int] = None,
):
    if channel_names is None:
        channel_names = EEG_CHANNEL_NAMES_59[:len(channel_importance)]

    sorted_idx = np.argsort(channel_importance)[::-1]
    if top_k is not None:
        sorted_idx = sorted_idx[:top_k]

    names = [channel_names[i] for i in sorted_idx]
    vals = channel_importance[sorted_idx]

    cmap = plt.cm.YlOrRd
    norm = Normalize(vmin=vals.min(), vmax=vals.max())
    colors = [cmap(norm(v)) for v in vals]

    fig_h = max(4, len(names) * 0.25)
    fig, ax = plt.subplots(1, 1, figsize=(8, fig_h))
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="white", linewidth=0.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Channel Importance (Gradient × Input)", fontsize=10)
    ax.set_title(title, fontsize=12)

    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=6, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  [Barplot] saved to {save_path}")


# =========================================================================
# 绘图：头皮拓扑图（论文级别，类似 Brain-OF Figure 2a 风格）
# =========================================================================
def plot_topomap(
    channel_importance: np.ndarray,
    save_path: str,
    channel_names: Optional[List[str]] = None,
    title: str = "EEG Channel Contribution Topomap",
    cmap: str = "RdBu_r",
    figsize: Tuple[float, float] = (7, 6),
):
    """
    绘制论文级 EEG 头皮拓扑图。

    Args:
        channel_importance: [59] numpy 数组
        save_path: 保存路径
        channel_names: 通道名称列表
        title: 标题
        cmap: 颜色映射，"RdBu_r"=红蓝发散（同 Brain-OF），"YlOrRd"=暖色
        figsize: 图尺寸
    """
    if channel_names is None:
        channel_names = EEG_CHANNEL_NAMES_59[:len(channel_importance)]

    try:
        import mne

        # 创建 Info，使用 standard_1005 montage（比 1020 更完整，包含 PO5/PO6 等）
        info = mne.create_info(ch_names=list(channel_names), sfreq=1000, ch_types="eeg")
        montage = mne.channels.make_standard_montage("standard_1005")
        info.set_montage(montage, on_missing="warn")

        # 发散颜色：以 0 为中心对称
        vmax = np.abs(channel_importance).max()
        vmin = -vmax if cmap in ("RdBu_r", "RdBu", "coolwarm", "seismic") else 0

        fig, ax = plt.subplots(1, 1, figsize=figsize)
        im, _ = mne.viz.plot_topomap(
            channel_importance,
            info,
            axes=ax,
            cmap=cmap,
            vlim=(vmin, vmax),
            show=False,
            contours=8,
            sensors=True,
            sphere="auto",
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.05)
        cbar.set_label("Channel Contribution", fontsize=11)
        cbar.ax.tick_params(labelsize=9)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  [Topomap] saved to {save_path}")
    except ImportError:
        print("  [WARN] mne 未安装，跳过拓扑图 (pip install mne)")
    except Exception as e:
        print(f"  [WARN] 拓扑图绘制失败: {e}")


# =========================================================================
# 主函数
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="EEG 59 通道重要性热力图（轻量版）")
    parser.add_argument("--sample_id", type=int, nargs="+", default=[0])
    parser.add_argument("--lora_dir", type=str, default="style_adapter_eeg_1-80/checkpoint-4500/")
    parser.add_argument("--dataset", type=str, default="1108_04valstyle/val1-80.pt")
    parser.add_argument("--output_dir", type=str, default="results/channel_heatmaps")
    parser.add_argument("--top_k", type=int, default=None, help="只显示前 k 个最重要的通道")
    parser.add_argument("--device", type=str, default=None,
                        help="计算设备，默认自动检测 cuda > mps > cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"[Device] {device}")

    # ---- 1. 加载 EEG Encoder（不需要 Flux）----
    print("[1/2] Loading EEG encoder...")
    eeg_encoder = EEGEncoder(device=device, dtype=torch.float32)
    ckpt = torch.load(Path(args.lora_dir) / "eeg_encoder_weights.pt", map_location=device)
    eeg_encoder.load_state_dict({k.replace("module.", ""): v for k, v in ckpt.items()}, strict=True)
    eeg_encoder.eval()
    print("  EEG encoder loaded.")

    # ---- 2. 加载数据集 ----
    print("[2/2] Loading dataset...")
    data = torch.load(args.dataset, map_location="cpu")
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and "items" in data:
        items = data["items"]
    else:
        items = data
    print(f"  Dataset: {len(items)} samples")

    # ---- 3. 逐样本计算 ----
    for sid in args.sample_id:
        if sid >= len(items):
            print(f"[WARN] sample_id={sid} 超出范围 (len={len(items)}), 跳过")
            continue

        item = items[sid]
        eeg = item["eeg"]                          # [59, 1000]
        name = str(item.get("name", f"sample_{sid}"))
        print(f"\n===== Sample {sid}: {name} =====")

        # 计算通道重要性
        channel_imp = compute_channel_importance(
            eeg_raw=eeg.unsqueeze(0),
            eeg_encoder=eeg_encoder,
            device=device,
        )

        # 打印 Top-10
        sorted_idx = np.argsort(channel_imp)[::-1]
        print("  Top-10 channels:")
        for rank, idx in enumerate(sorted_idx[:10]):
            print(f"    {rank+1}. {EEG_CHANNEL_NAMES_59[idx]:>5s}  importance={channel_imp[idx]:.4f}")

        # 柱状图
        plot_barplot(
            channel_imp,
            save_path=os.path.join(args.output_dir, f"{name}_channel_barplot.png"),
            title=f"{name} — EEG Channel Importance",
            top_k=args.top_k,
        )

        # 拓扑图
        plot_topomap(
            channel_imp,
            save_path=os.path.join(args.output_dir, f"{name}_channel_topomap.png"),
            title=f"{name} — EEG Channel Topomap",
        )

        torch.cuda.empty_cache()

    print(f"\nDone! All channel heatmaps saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
