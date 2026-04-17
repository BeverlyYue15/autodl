"""
Uni-Neur2Img Method Figure Generator
=====================================
Generates a publication-quality CVPR method overview figure
matching the style of Figure 2 in the paper.

Usage:
    python generate_method_figure.py
    # Output: method_figure.pdf, method_figure.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ArrowStyle
import numpy as np

# ===========================================================================
# Color Palette
# ===========================================================================
C_FROZEN    = "#4A90D9"   # blue  - frozen components
C_FROZEN_L  = "#B8D4F0"   # light blue fill
C_TRAIN     = "#E8833A"   # orange - trainable
C_TRAIN_L   = "#FADDC7"   # light orange fill
C_LORA      = "#C0392B"   # red accent - LoRA
C_LORA_L    = "#F5B7B1"
C_BG        = "#F8F9FA"   # panel background
C_ARROW     = "#2C3E50"   # arrow color
C_TEXT_DIM  = "#7F8C8D"   # dim annotation text
C_MASK_PASS = "#27AE60"   # green  (mask = pass)
C_MASK_BLOCK= "#E74C3C"   # red    (mask = block)
C_MASK_BG   = "#ECF0F1"

# ===========================================================================
# Helper: draw a rounded box with title
# ===========================================================================
def draw_box(ax, xy, w, h, title, subtitle=None, color=C_FROZEN,
             fill=C_FROZEN_L, fontsize=10, title_fontsize=11,
             alpha=0.85, zorder=2, rounded=True):
    """Draw a labeled rounded rectangle."""
    x, y = xy
    style = "round,pad=0.02,rounding_size=0.02" if rounded else "square,pad=0.02"
    box = FancyBboxPatch((x, y), w, h, boxstyle=style,
                         facecolor=fill, edgecolor=color,
                         linewidth=1.8, alpha=alpha, zorder=zorder)
    ax.add_patch(box)
    # Title
    ty = y + h * 0.65 if subtitle else y + h * 0.5
    ax.text(x + w / 2, ty, title, ha="center", va="center",
            fontsize=title_fontsize, fontweight="bold", color=color, zorder=zorder + 1)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=fontsize - 1, color=C_TEXT_DIM, style="italic", zorder=zorder + 1)
    return box


def draw_arrow(ax, xy_from, xy_to, color=C_ARROW, lw=1.5, style="-|>",
               connectionstyle="arc3,rad=0", zorder=1):
    """Draw an arrow between two points."""
    arr = FancyArrowPatch(xy_from, xy_to,
                          arrowstyle=style, color=color, lw=lw,
                          connectionstyle=connectionstyle,
                          mutation_scale=14, zorder=zorder)
    ax.add_patch(arr)
    return arr


def draw_shape_label(ax, x, y, text, fontsize=7.5):
    """Draw a dim tensor shape annotation."""
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=C_TEXT_DIM, style="italic", zorder=5)


# ===========================================================================
# Left Panel: Main Pipeline
# ===========================================================================
def draw_left_panel(ax):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title("Method", fontsize=14, fontweight="bold", pad=12, loc="left")

    bw = 0.42   # box width
    bh = 0.08   # box height
    cx = 0.30   # center x of main column

    # ---------- EEG Signal input ----------
    y_eeg = 0.93
    ax.text(cx + bw / 2, y_eeg, "EEG Signal", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.3", fc="#D5F5E3", ec="#27AE60", lw=1.2))
    draw_shape_label(ax, cx + bw / 2 + 0.22, y_eeg, "[59 x 1000]")

    # ---------- CS3 Encoder ----------
    y_cs3 = 0.76
    draw_box(ax, (cx, y_cs3), bw, 0.11, "CS3 Encoder",
             "S4-Full | S4-Low | FPP  ->  MLP  ->  Conv",
             color=C_TRAIN, fill=C_TRAIN_L, title_fontsize=11)
    draw_arrow(ax, (cx + bw / 2, y_eeg - 0.035), (cx + bw / 2, y_cs3 + 0.11))
    draw_shape_label(ax, cx + bw + 0.06, y_cs3 + 0.055, "Z [16x64x64]")

    # ---------- Neural Adapter ----------
    y_adapt = 0.58
    draw_box(ax, (cx, y_adapt), bw, 0.11, "Neural Adapter",
             "Global: GAP->FC->768  |  Seq: Conv1x1->512x4096",
             color=C_TRAIN, fill=C_TRAIN_L, title_fontsize=11)
    draw_arrow(ax, (cx + bw / 2, y_cs3), (cx + bw / 2, y_adapt + 0.11))

    # e_pool, e_seq labels
    draw_shape_label(ax, cx + bw + 0.06, y_adapt + 0.075, "e_pool [768]")
    draw_shape_label(ax, cx + bw + 0.06, y_adapt + 0.04, "e_seq [512x4096]")

    # ---------- DiT (Flux Kontext) + NSIM ----------
    y_dit = 0.30
    dit_h = 0.20
    draw_box(ax, (cx - 0.08, y_dit), bw + 0.16, dit_h,
             "DiT with Causal Attention  (Flux Kontext)",
             None, color=C_FROZEN, fill=C_FROZEN_L, title_fontsize=11)

    # Sub-labels inside DiT
    ax.text(cx + bw / 2, y_dit + dit_h * 0.62,
            "19x Double-Stream  +  38x Single-Stream",
            ha="center", va="center", fontsize=8.5, color=C_FROZEN)

    # LoRA badge
    lora_x = cx + 0.01
    lora_y = y_dit + 0.03
    lora_w = 0.13
    lora_h = 0.05
    draw_box(ax, (lora_x, lora_y), lora_w, lora_h, "LoRA", None,
             color=C_LORA, fill=C_LORA_L, fontsize=8, title_fontsize=9)

    # Feed Forward badge
    ff_x = lora_x + lora_w + 0.04
    draw_box(ax, (ff_x, lora_y), 0.16, lora_h, "Feed Forward", None,
             color=C_FROZEN, fill=C_FROZEN_L, fontsize=8, title_fontsize=9)

    # Causal Mask badge
    cm_x = ff_x + 0.16 + 0.04
    draw_box(ax, (cm_x, lora_y), 0.15, lora_h, "Causal Mask", None,
             color="#8E44AD", fill="#E8DAEF", fontsize=8, title_fontsize=9)

    draw_arrow(ax, (cx + bw / 2, y_adapt), (cx + bw / 2, y_dit + dit_h))

    # ---------- Combined Stream annotation ----------
    ax.text(cx + bw / 2, y_dit + dit_h * 0.42,
            "Combined Stream:  Text  |  Image  |  EEG  |  Others",
            ha="center", va="center", fontsize=8, color=C_TEXT_DIM, style="italic")

    # ---------- VAE Decoder ----------
    y_vae = 0.16
    draw_box(ax, (cx + 0.05, y_vae), bw - 0.10, bh, "VAE (Decoder)", None,
             color=C_FROZEN, fill=C_FROZEN_L)
    draw_arrow(ax, (cx + bw / 2, y_dit), (cx + bw / 2, y_vae + bh))

    # ---------- Output Image ----------
    y_out = 0.04
    ax.text(cx + bw / 2, y_out, "Output Image", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FADBD8", ec="#E74C3C", lw=1.2))
    draw_arrow(ax, (cx + bw / 2, y_vae), (cx + bw / 2, y_out + 0.028))

    # ========== Side inputs ==========

    # --- Reference Image (left side) ---
    ref_x = -0.02
    ref_y = 0.45
    ax.text(ref_x, ref_y + 0.06, "Ref Image", ha="center", va="center",
            fontsize=9, fontweight="bold", color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.25", fc="#D6EAF8", ec=C_FROZEN, lw=1))
    draw_shape_label(ax, ref_x, ref_y + 0.02, "[H x W x 3]")

    # VAE Encoder
    vae_enc_y = ref_y - 0.06
    draw_box(ax, (ref_x - 0.06, vae_enc_y), 0.12, 0.05, "VAE", None,
             color=C_FROZEN, fill=C_FROZEN_L, fontsize=8, title_fontsize=9)
    draw_arrow(ax, (ref_x, ref_y + 0.015), (ref_x, vae_enc_y + 0.05))
    draw_shape_label(ax, ref_x + 0.09, vae_enc_y + 0.025, "s_cond")

    # Arrow from VAE enc into DiT
    draw_arrow(ax, (ref_x + 0.06, vae_enc_y + 0.025),
               (cx - 0.08, y_dit + dit_h * 0.5),
               connectionstyle="arc3,rad=-0.2")

    # --- Text / CLIP/T5 (right side) ---
    txt_x = 0.88
    txt_y = 0.55
    ax.text(txt_x, txt_y + 0.05, "Text Prompt", ha="center", va="center",
            fontsize=9, fontweight="bold", color="#2C3E50",
            bbox=dict(boxstyle="round,pad=0.25", fc="#D6EAF8", ec=C_FROZEN, lw=1))
    ax.text(txt_x, txt_y + 0.01, "(Optional)", ha="center", va="center",
            fontsize=7, color=C_TEXT_DIM, style="italic")

    # CLIP/T5 box
    clip_y = txt_y - 0.08
    draw_box(ax, (txt_x - 0.07, clip_y), 0.14, 0.06, "CLIP/T5", None,
             color=C_FROZEN, fill=C_FROZEN_L, fontsize=8, title_fontsize=9)
    draw_arrow(ax, (txt_x, txt_y - 0.005), (txt_x, clip_y + 0.06))
    draw_shape_label(ax, txt_x, clip_y - 0.02, "pooled [768]\nseq [512x4096]")

    # Arrow from CLIP into DiT
    draw_arrow(ax, (txt_x - 0.07, clip_y + 0.03),
               (cx + bw + 0.08, y_dit + dit_h * 0.7),
               connectionstyle="arc3,rad=0.2")

    # ========== Legend ==========
    legend_y = 0.0
    legend_elements = [
        mpatches.Patch(facecolor=C_TRAIN_L, edgecolor=C_TRAIN, lw=1.5, label="Trainable"),
        mpatches.Patch(facecolor=C_FROZEN_L, edgecolor=C_FROZEN, lw=1.5, label="Frozen"),
        mpatches.Patch(facecolor=C_LORA_L, edgecolor=C_LORA, lw=1.5, label="LoRA (Trainable)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8,
              framealpha=0.8, edgecolor="#BDC3C7", ncol=3,
              bbox_to_anchor=(1.05, -0.04))


# ===========================================================================
# Right Panel: NSIM Detail
# ===========================================================================
def draw_right_panel(fig):
    """Draw LoRA injection diagram and Causal Attention mask."""

    # ---------- Sub-panel 1: Conditional Injection LoRA ----------
    ax1 = fig.add_axes([0.58, 0.52, 0.38, 0.42])
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    ax1.axis("off")
    ax1.set_title("Conditional Injection LoRA", fontsize=11,
                  fontweight="bold", pad=8, color=C_LORA)

    # QKV features input
    ax1.text(0.15, 0.95, "QKV\nfeatures", ha="center", va="center",
             fontsize=9, fontweight="bold", color="#2C3E50",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec=C_FROZEN, lw=1))

    # Token regions
    regions = [
        (0.0, 0.72, 0.15, 0.06, "Text", C_FROZEN, C_FROZEN_L),
        (0.18, 0.72, 0.18, 0.06, "Image", C_FROZEN, C_FROZEN_L),
        (0.39, 0.72, 0.14, 0.06, "EEG", C_TRAIN, C_TRAIN_L),
        (0.56, 0.72, 0.18, 0.06, "Other cond", C_FROZEN, C_FROZEN_L),
    ]
    for rx, ry, rw, rh, label, ec, fc in regions:
        draw_box(ax1, (rx, ry), rw, rh, label, None,
                 color=ec, fill=fc, fontsize=7, title_fontsize=8)

    draw_arrow(ax1, (0.15, 0.88), (0.37, 0.78))

    # W (frozen) projection
    w_y = 0.50
    draw_box(ax1, (0.0, w_y), 0.20, 0.10, "W", "QKV Proj.",
             color=C_FROZEN, fill=C_FROZEN_L, fontsize=7, title_fontsize=10)

    # LoRA branches (one per region with EEG)
    lora_labels = [
        (0.28, "W", C_FROZEN),
        (0.42, "B", C_LORA),
        (0.56, "W", C_FROZEN),
        (0.70, "B", C_LORA),
        (0.84, "W", C_FROZEN),
        (0.98, "B", C_LORA),  # (this is supposed to be for 'Other cond')
    ]

    # Simplified: show W + LoRA(B x A) for each token type
    # W proj + LoRA for Text, Image, EEG, Other
    branch_y = 0.50
    bw_sm = 0.08
    labels_top = ["W\nQKV\nProj.", "W\nQKV\nProj.  +", "B        A\nLoRA", "W\nQKV\nProj.  +", "B        A\nLoRA"]

    # Redraw: cleaner layout
    # Row: [W_proj] for Text, [W_proj] for Image, [W_proj + LoRA(B*A)] for EEG, [W_proj] for Other
    col_x = [0.02, 0.22, 0.42, 0.70]
    col_labels = ["Text", "Image", "EEG", "Other cond"]
    col_colors = [C_FROZEN, C_FROZEN, C_TRAIN, C_FROZEN]

    for i, (cx, lab, cc) in enumerate(zip(col_x, col_labels, col_colors)):
        # W proj box
        draw_box(ax1, (cx, w_y), 0.15, 0.10, "W", None,
                 color=C_FROZEN, fill=C_FROZEN_L, fontsize=7, title_fontsize=9)
        # Arrow from token region down
        draw_arrow(ax1, (cx + 0.075, 0.72), (cx + 0.075, w_y + 0.10))

        if lab == "EEG":
            # LoRA branch for EEG
            lora_bx = cx + 0.17
            draw_box(ax1, (lora_bx, w_y + 0.02), 0.06, 0.06, "B", None,
                     color=C_LORA, fill=C_LORA_L, fontsize=7, title_fontsize=9)
            draw_box(ax1, (lora_bx + 0.08, w_y + 0.02), 0.06, 0.06, "A", None,
                     color=C_LORA, fill=C_LORA_L, fontsize=7, title_fontsize=9)
            # Arrow from EEG token to LoRA A
            draw_arrow(ax1, (cx + 0.15 + 0.02, 0.72),
                       (lora_bx + 0.11, w_y + 0.08),
                       connectionstyle="arc3,rad=-0.15", color=C_LORA)
            # Plus sign
            ax1.text(cx + 0.16, w_y + 0.05, "+", ha="center", va="center",
                     fontsize=12, fontweight="bold", color=C_LORA)

    # Tokens output row
    out_y = 0.35
    ax1.text(0.37, out_y, "Tokens", ha="center", va="center",
             fontsize=10, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec=C_FROZEN, lw=1))
    for cx in col_x:
        draw_arrow(ax1, (cx + 0.075, w_y), (0.37, out_y + 0.03),
                   connectionstyle="arc3,rad=0")

    # ---------- Sub-panel 2: Causal Attention Mask ----------
    ax2 = fig.add_axes([0.58, 0.06, 0.38, 0.42])
    ax2.set_title("Causal Attention Mask", fontsize=11,
                  fontweight="bold", pad=8, color="#8E44AD")

    # Create mask matrix
    n = 40
    mask = np.ones((n, n)) * 0.85  # default: blocked (light red)

    # Regions: Text=0:8, Image=8:24, EEG=24:32, Other=32:40
    text_end = 8
    img_end = 24
    eeg_end = 32
    other_end = 40

    regions_def = [
        (0, text_end, "Text"),
        (text_end, img_end, "Image"),
        (img_end, eeg_end, "EEG"),
        (eeg_end, other_end, "Other\ncond"),
    ]

    # Build causal mask:
    # Query (rows) = Text, Image, EEG, Other
    # Key (cols) = Text, Image, EEG, Other

    # Generation tokens (Text + Image) can attend to everything
    mask[:img_end, :] = 0.2  # pass (green-ish)

    # EEG tokens can only attend to themselves
    mask[img_end:eeg_end, :] = 0.85  # blocked
    mask[img_end:eeg_end, img_end:eeg_end] = 0.2  # self-attend

    # Other cond tokens can only attend to themselves
    mask[eeg_end:other_end, :] = 0.85
    mask[eeg_end:other_end, eeg_end:other_end] = 0.2

    # Custom colormap: green=pass, red=block
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("mask",
           [(0.0, "#A9DFBF"), (0.5, "#FDEBD0"), (1.0, "#F5B7B1")])

    ax2.imshow(mask, cmap=cmap, aspect="equal", vmin=0, vmax=1,
               interpolation="nearest")

    # Grid lines between regions
    for boundary in [text_end, img_end, eeg_end]:
        ax2.axhline(y=boundary - 0.5, color="white", lw=2)
        ax2.axvline(x=boundary - 0.5, color="white", lw=2)

    # Labels
    for start, end, label in regions_def:
        mid = (start + end) / 2 - 0.5
        ax2.text(-2.5, mid, label, ha="center", va="center",
                 fontsize=8, fontweight="bold", rotation=0)
        ax2.text(mid, n + 1.5, label, ha="center", va="center",
                 fontsize=8, fontweight="bold")

    ax2.set_xlim(-5, n)
    ax2.set_ylim(n + 3, -3)
    ax2.set_xticks([])
    ax2.set_yticks([])

    # Axis labels
    ax2.text(-4.5, n / 2 - 0.5, "Query", ha="center", va="center",
             fontsize=10, fontweight="bold", rotation=90)
    ax2.text(n / 2 - 0.5, -2, "Key", ha="center", va="center",
             fontsize=10, fontweight="bold")

    # Legend for mask
    ax2.text(n + 0.5, 5, "= Attend", fontsize=7, va="center",
             color="#27AE60", fontweight="bold")
    ax2.plot(n - 1, 5, "s", color="#A9DFBF", markersize=8)

    ax2.text(n + 0.5, 8, "= Blocked", fontsize=7, va="center",
             color="#E74C3C", fontweight="bold")
    ax2.plot(n - 1, 8, "s", color="#F5B7B1", markersize=8)

    # Border
    for spine in ax2.spines.values():
        spine.set_visible(False)


# ===========================================================================
# Main
# ===========================================================================
def main():
    fig = plt.figure(figsize=(16, 9), facecolor="white")

    # Left panel: main pipeline
    ax_left = fig.add_axes([0.02, 0.02, 0.52, 0.94])
    draw_left_panel(ax_left)

    # Right panel: NSIM details (2 sub-panels)
    draw_right_panel(fig)

    # Super title
    fig.text(0.5, 0.97,
             "Uni-Neur2Img: Unified Neural Signal-Guided Image Generation, "
             "Editing, and Stylization",
             ha="center", va="center", fontsize=13, fontweight="bold",
             color="#2C3E50")

    # Save
    fig.savefig("method_figure.png", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig("method_figure.pdf", bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print("Saved: method_figure.png, method_figure.pdf")


if __name__ == "__main__":
    main()
