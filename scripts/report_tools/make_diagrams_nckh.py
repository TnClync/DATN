#!/usr/bin/env python3
"""
Publication-Quality (NCKH / IEEE / ACM RecSys) Architecture Diagrams Generator.
Produces high-resolution PNG (300 DPI) and scalable vector SVG for:
1. Early Fusion V3 (Triển khai chính: DCN-V2 + Deep MLP + Listwise Softmax)
2. RGH v4 (Mô hình nghiên cứu đề xuất: CF-Anchored Residual Gated Hybrid)
3. Pipeline tổng thể 2 tầng (Two-stage Retrieval & Reranking)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- Academic Styling Palette -----------------
C_BG = "#FFFFFF"
C_PANEL = "#F8FAFC"
C_PANEL_BORDER = "#CBD5E1"

C_BLUE_DARK = "#1E3A8A"
C_BLUE_MID = "#2563EB"
C_BLUE_LIGHT = "#EFF6FF"
C_BLUE_BORDER = "#93C5FD"

C_TEAL_DARK = "#065F46"
C_TEAL_MID = "#059669"
C_TEAL_LIGHT = "#ECFDF5"
C_TEAL_BORDER = "#A7F3D0"

C_PURPLE_DARK = "#4C1D95"
C_PURPLE_MID = "#7C3AED"
C_PURPLE_LIGHT = "#F5F3FF"
C_PURPLE_BORDER = "#C4B5FD"

C_AMBER_DARK = "#92400E"
C_AMBER_MID = "#D97706"
C_AMBER_LIGHT = "#FFFBEB"
C_AMBER_BORDER = "#FDE68A"

C_ROSE_DARK = "#991B1B"
C_ROSE_MID = "#DC2626"
C_ROSE_LIGHT = "#FEF2F2"
C_ROSE_BORDER = "#FECACA"

C_SLATE_DARK = "#0F172A"
C_SLATE_MID = "#334155"
C_SLATE_LIGHT = "#F1F5F9"
C_SLATE_BORDER = "#94A3B8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "text.color": C_SLATE_DARK,
    "savefig.dpi": 300,
})

def draw_rect(ax, x, y, w, h, bg, border, lw=1.2, r=0.015, z=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        linewidth=lw,
        edgecolor=border,
        facecolor=bg,
        zorder=z,
        alpha=alpha
    )
    ax.add_patch(p)
    return p

def draw_op(ax, x, y, text, radius=0.018, bg=C_BG, border=C_SLATE_MID, fg=C_SLATE_DARK, fs=12, z=5):
    # Circle operator symbol like ⊕, ⊙, ⊗
    c = Circle((x, y), radius, facecolor=bg, edgecolor=border, linewidth=1.2, zorder=z)
    ax.add_patch(c)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=fg, zorder=z+1)

def draw_arrow(ax, p1, p2, color=C_SLATE_MID, lw=1.3, style="-|>", ms=12, z=3):
    ax.annotate(
        "",
        xy=p2, xycoords="data",
        xytext=p1, textcoords="data",
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            mutation_scale=ms,
            shrinkA=0, shrinkB=0,
            capstyle="round",
            joinstyle="round"
        ),
        zorder=z
    )

def draw_ortho_arrow(ax, points, color=C_SLATE_MID, lw=1.3, style="-|>", ms=12, z=3):
    for i in range(len(points) - 2):
        p1, p2 = points[i], points[i+1]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=z)
    draw_arrow(ax, points[-2], points[-1], color=color, lw=lw, style=style, ms=ms, z=z)

# =========================================================================
# 1. EARLY FUSION V3 ARCHITECTURE (IEEE / RecSys Style)
# =========================================================================
def make_early_fusion_nckh():
    fig, ax = plt.subplots(figsize=(15.5, 10.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Section 0: Caption / Title Header (Clean academic styling)
    ax.text(0.5, 0.965, "Early Fusion V3: Deep & Cross Network with Listwise Optimization",
            ha="center", va="center", fontsize=14, fontweight="bold", color=C_SLATE_DARK)
    ax.text(0.5, 0.940, r"Input Dimension $D = 1671$ $\cdot$ 3-Layer Cross Network $\cdot$ 4-Layer Deep MLP $\cdot$ Listwise Softmax ($\tau = 0.2$)",
            ha="center", va="center", fontsize=9.5, color=C_SLATE_MID)

    # ----------------- LAYER 1: Raw Inputs & Embeddings -----------------
    draw_rect(ax, 0.03, 0.04, 0.94, 0.17, C_PANEL, C_PANEL_BORDER, lw=1.0, r=0.012, z=1)
    ax.text(0.045, 0.185, "LAYER 1: MULTI-MODAL EMBEDDING & REPRESENTATION LAYER",
            fontsize=8.5, fontweight="bold", color=C_SLATE_MID)

    blocks = [
        ("ALS CF Factors", r"$\mathbf{u}_{\mathrm{ALS}} \in \mathbb{R}^{32}$", r"$\mathbf{v}_{\mathrm{ALS}} \in \mathbb{R}^{32}$", "64 dims", C_BLUE_LIGHT, C_BLUE_BORDER, C_BLUE_DARK),
        ("BPR Pairwise Factors", r"$\mathbf{u}_{\mathrm{BPR}} \in \mathbb{R}^{32}$", r"$\mathbf{v}_{\mathrm{BPR}} \in \mathbb{R}^{32}$", "64 dims", C_BLUE_LIGHT, C_BLUE_BORDER, C_BLUE_DARK),
        ("SBERT v2 Text Profiles", r"$\mathbf{u}_{\mathrm{text}} \in \mathbb{R}^{768}$", r"$\mathbf{v}_{\mathrm{text}} \in \mathbb{R}^{768}$", "1,536 dims", C_TEAL_LIGHT, C_TEAL_BORDER, C_TEAL_DARK),
        ("Statistics & Context", r"$z_{\mathrm{cf}}, z_{\mathrm{bpr}}, z_{\mathrm{txt}}$", r"$\log(1+\mathrm{pop}), \log(1+\mathrm{hist})$", "5 dims", C_AMBER_LIGHT, C_AMBER_BORDER, C_AMBER_DARK),
    ]

    bx_width = 0.21
    gap = 0.02
    start_x = 0.05
    for i, (title, u_str, v_str, dim_str, bg, border, fg) in enumerate(blocks):
        bx = start_x + i * (bx_width + gap)
        draw_rect(ax, bx, 0.058, bx_width, 0.11, bg, border, lw=1.2, r=0.01)
        ax.text(bx + bx_width/2, 0.145, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=fg)
        lbl = u_str + r" $\Vert$ " + v_str
        ax.text(bx + bx_width/2, 0.115, lbl, ha="center", va="center", fontsize=9, color=C_SLATE_DARK)
        ax.text(bx + bx_width/2, 0.082, f"Sub-vector: {dim_str} (L2-Normalized)", ha="center", va="center", fontsize=8, color=C_SLATE_MID)
        # Upward arrow to concat
        draw_arrow(ax, (bx + bx_width/2, 0.168), (bx + bx_width/2, 0.235), color=C_SLATE_MID, lw=1.2)

    # ----------------- LAYER 2: Feature Concatenation Bar -----------------
    draw_rect(ax, 0.05, 0.235, 0.90, 0.045, C_SLATE_LIGHT, C_SLATE_MID, lw=1.4, r=0.008)
    ax.text(0.5, 0.257, r"Concatenated Feature Vector $\mathbf{x}_0 = [\mathbf{u}_{\mathrm{CF}} \Vert \mathbf{v}_{\mathrm{CF}} \Vert \mathbf{u}_{\mathrm{BPR}} \Vert \mathbf{v}_{\mathrm{BPR}} \Vert \mathbf{u}_{\mathrm{txt}} \Vert \mathbf{v}_{\mathrm{txt}} \Vert \mathbf{z} \Vert \mathbf{ctx}] \in \mathbb{R}^{1671}$",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_SLATE_DARK)

    # Bifurcation arrows from Concat to Cross Network & Deep MLP
    draw_ortho_arrow(ax, [(0.27, 0.280), (0.27, 0.33)], color=C_PURPLE_MID, lw=1.5)
    draw_ortho_arrow(ax, [(0.73, 0.280), (0.73, 0.33)], color=C_BLUE_MID, lw=1.5)

    # ----------------- LAYER 3A: Cross Network (Left Stream) -----------------
    draw_rect(ax, 0.05, 0.33, 0.43, 0.40, C_PURPLE_LIGHT, C_PURPLE_BORDER, lw=1.2, r=0.012)
    ax.text(0.07, 0.705, "STREAM A: EXPLICIT DCN-V2 CROSS NETWORK", fontsize=9, fontweight="bold", color=C_PURPLE_DARK)
    ax.text(0.07, 0.685, r"Recursive formula: $\mathbf{x}_{l+1} = \mathbf{x}_0 \odot (\mathbf{W}_l \mathbf{x}_l) + \mathbf{x}_l$, $\mathbf{W}_l \in \mathbb{R}^{1671 \times 1671}$",
            fontsize=8.2, color=C_PURPLE_DARK)

    cross_layers = [
        ("Cross Layer 1", r"$\mathbf{x}_1 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_0 \mathbf{x}_0) + \mathbf{x}_0$", 0.615),
        ("Cross Layer 2", r"$\mathbf{x}_2 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_1 \mathbf{x}_1) + \mathbf{x}_1$", 0.525),
        ("Cross Layer 3", r"$\mathbf{x}_3 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_2 \mathbf{x}_2) + \mathbf{x}_2$", 0.435),
    ]

    for title, formula, y_pos in cross_layers:
        draw_rect(ax, 0.075, y_pos - 0.027, 0.38, 0.054, C_BG, C_PURPLE_MID, lw=1.1, r=0.008)
        ax.text(0.09, y_pos + 0.008, title, fontsize=8.5, fontweight="bold", color=C_PURPLE_DARK)
        ax.text(0.265, y_pos - 0.008, formula, ha="center", va="center", fontsize=8.5, color=C_SLATE_DARK)

    # Arrows between cross layers
    draw_arrow(ax, (0.265, 0.33), (0.265, 0.408), color=C_PURPLE_MID, lw=1.3)
    draw_arrow(ax, (0.265, 0.462), (0.265, 0.498), color=C_PURPLE_MID, lw=1.3)
    draw_arrow(ax, (0.265, 0.552), (0.265, 0.588), color=C_PURPLE_MID, lw=1.3)

    # Skip-connection line representing x0 broadcast
    ax.plot([0.065, 0.065], [0.35, 0.645], color=C_PURPLE_MID, lw=1.0, ls="--")
    ax.text(0.062, 0.50, r"$\mathbf{x}_0$ feed", ha="right", va="center", fontsize=7.5, color=C_PURPLE_DARK, rotation=90)

    # Cross Output Mean Pooling
    draw_rect(ax, 0.12, 0.355, 0.29, 0.042, C_BG, C_PURPLE_DARK, lw=1.2, r=0.008)
    ax.text(0.265, 0.376, r"Mean Pooling: $\bar{x}_{\mathrm{cross}} = \frac{1}{D}\sum_{k=1}^D x_{3,k} \in \mathbb{R}^1$",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_PURPLE_DARK)
    draw_arrow(ax, (0.265, 0.642), (0.47, 0.642), color=C_PURPLE_MID, lw=1.0) # side loop

    # ----------------- LAYER 3B: Deep MLP (Right Stream) -----------------
    draw_rect(ax, 0.52, 0.33, 0.43, 0.40, C_BLUE_LIGHT, C_BLUE_BORDER, lw=1.2, r=0.012)
    ax.text(0.54, 0.705, "STREAM B: DEEP NON-LINEAR REPRESENTATION (MLP)", fontsize=9, fontweight="bold", color=C_BLUE_DARK)
    ax.text(0.54, 0.685, "Optimizer: AdamW · lr = 1e-3 · weight_decay = 1e-4 · Grad-clip = 1.0",
            fontsize=8.2, color=C_BLUE_DARK)

    mlp_layers = [
        ("Dense Layer 1", r"$\mathbf{h}_1 = \mathrm{ReLU}(\mathbf{W}_1 \mathbf{x}_0 + \mathbf{b}_1)$", r"$1671 \to 512$", "Dropout(p=0.2)", 0.615),
        ("Dense Layer 2", r"$\mathbf{h}_2 = \mathrm{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)$", r"$512 \to 256$", "Dropout(p=0.1)", 0.525),
        ("Dense Layer 3", r"$\mathbf{h}_3 = \mathrm{ReLU}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3)$", r"$256 \to 128$", "None", 0.435),
        ("Readout Layer", r"$s_{\mathrm{deep}} = \mathbf{W}_4 \mathbf{h}_3 + b_4$", r"$128 \to 1$", "Scalar score", 0.355),
    ]

    for title, formula, shape_str, drop_str, y_pos in mlp_layers:
        draw_rect(ax, 0.54, y_pos - 0.027, 0.39, 0.054, C_BG, C_BLUE_MID, lw=1.1, r=0.008)
        ax.text(0.555, y_pos + 0.008, title, fontsize=8.5, fontweight="bold", color=C_BLUE_DARK)
        ax.text(0.705, y_pos - 0.008, formula, ha="center", va="center", fontsize=8.5, color=C_SLATE_DARK)
        ax.text(0.915, y_pos, shape_str, ha="right", va="center", fontsize=8, fontweight="bold", color=C_SLATE_MID)

    draw_arrow(ax, (0.735, 0.33), (0.735, 0.382), color=C_BLUE_MID, lw=1.3)
    draw_arrow(ax, (0.735, 0.409), (0.735, 0.462), color=C_BLUE_MID, lw=1.3)
    draw_arrow(ax, (0.735, 0.489), (0.735, 0.552), color=C_BLUE_MID, lw=1.3)
    draw_arrow(ax, (0.735, 0.579), (0.735, 0.642), color=C_BLUE_MID, lw=1.3)

    # ----------------- LAYER 4: Residual Readout & Aggregation -----------------
    draw_op(ax, 0.50, 0.775, "+", radius=0.020, bg=C_AMBER_LIGHT, border=C_AMBER_MID, fg=C_AMBER_DARK, fs=14)
    ax.text(0.50, 0.743, r"$\hat{s}(u,i) = s_{\mathrm{deep}} + \bar{x}_{\mathrm{cross}}$",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_SLATE_DARK)

    # Connect streams to + operator
    draw_ortho_arrow(ax, [(0.265, 0.73), (0.265, 0.775), (0.478, 0.775)], color=C_PURPLE_MID, lw=1.4)
    draw_ortho_arrow(ax, [(0.735, 0.73), (0.735, 0.775), (0.522, 0.775)], color=C_BLUE_MID, lw=1.4)

    # Arrow from + to Loss
    draw_arrow(ax, (0.50, 0.795), (0.50, 0.835), color=C_ROSE_MID, lw=1.5)

    # ----------------- LAYER 5: Loss Function & Ranking -----------------
    draw_rect(ax, 0.15, 0.835, 0.70, 0.088, C_ROSE_LIGHT, C_ROSE_BORDER, lw=1.3, r=0.012)
    ax.text(0.17, 0.898, "OPTIMIZATION: LISTWISE SAMPLED SOFTMAX LOSS", fontsize=9, fontweight="bold", color=C_ROSE_DARK)
    ax.text(0.50, 0.872,
            r"$\mathcal{L}_{\mathrm{listwise}} = -\log \frac{\exp(\hat{s}(u, i^+) / \tau)}{\exp(\hat{s}(u, i^+) / \tau) + \sum_{k=1}^{40} \exp(\hat{s}(u, i^-_k) / \tau)}$,   with Temperature $\tau = 0.20$",
            ha="center", va="center", fontsize=9.2, color=C_SLATE_DARK)
    ax.text(0.50, 0.848,
            r"Training: 1 Positive + 40 Hard/Random Negatives $\;\vert\;$ Test Evaluation: 1 Positive + 99 Negatives $\Rightarrow$ Recall@10 = 0.9004",
            ha="center", va="center", fontsize=8.2, color=C_ROSE_DARK)

    fig.tight_layout()
    png_path = OUT_DIR / "fig_6_4_early_fusion_nckh.png"
    svg_path = OUT_DIR / "fig_6_4_early_fusion_nckh.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path} and {svg_path}")

# =========================================================================
# 2. RGH v4 ARCHITECTURE (CF-Anchored Residual Gated Hybrid)
# =========================================================================
def make_rgh_nckh():
    fig, ax = plt.subplots(figsize=(15.5, 9.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.965, "CF-Anchored Residual Gated Hybrid (RGH v4) Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color=C_SLATE_DARK)
    ax.text(0.5, 0.940, r"Guaranteed CF Anchor $\cdot$ Negative-Biased Adaptive Gate ($b_g = -2.5 \Rightarrow g \approx 0.08$) $\cdot$ HR@10 = 0.7983 (+5.68 pts vs. LightGCN)",
            ha="center", va="center", fontsize=9.5, color=C_SLATE_MID)

    # ----------------- STAGE 1: Candidate Generation -----------------
    draw_rect(ax, 0.03, 0.65, 0.26, 0.26, C_PANEL, C_PANEL_BORDER, lw=1.1, r=0.012)
    ax.text(0.045, 0.885, "STAGE 1: CANDIDATE GENERATION", fontsize=8.5, fontweight="bold", color=C_SLATE_MID)

    sources = [
        ("ALS Implicit CF", "Top-60 candidates", C_BLUE_LIGHT, C_BLUE_BORDER),
        ("LightGCN Diffusion", "Top-60 candidates", C_BLUE_LIGHT, C_BLUE_BORDER),
        ("SBERT v2 Metadata", "Top-60 candidates", C_TEAL_LIGHT, C_TEAL_BORDER),
        ("Catalog Popularity", "Top-15 candidates", C_AMBER_LIGHT, C_AMBER_BORDER),
    ]
    for i, (src_name, desc, bg, bd) in enumerate(sources):
        sy = 0.835 - i * 0.052
        draw_rect(ax, 0.045, sy - 0.020, 0.23, 0.042, bg, bd, lw=1.0, r=0.006)
        ax.text(0.055, sy + 0.002, src_name, fontsize=8.2, fontweight="bold", color=C_SLATE_DARK)
        ax.text(0.265, sy + 0.002, desc, ha="right", fontsize=7.8, color=C_SLATE_MID)

    # Arrow to Dedup Union
    draw_arrow(ax, (0.29, 0.78), (0.33, 0.78), color=C_SLATE_MID, lw=1.3)

    # Union candidate box
    draw_rect(ax, 0.33, 0.68, 0.16, 0.20, C_BG, C_SLATE_MID, lw=1.2, r=0.010)
    ax.text(0.41, 0.845, "Candidate Union U", ha="center", va="center", fontsize=9, fontweight="bold", color=C_SLATE_DARK)
    ax.text(0.41, 0.810, r"$|\mathcal{U}| \approx 140 - 220$", ha="center", va="center", fontsize=8.5, color=C_SLATE_MID)
    ax.text(0.41, 0.760, "Per-user Z-score:\n" + r"$z_k = \frac{s_k - \mu_u}{\sigma_u + \epsilon}$",
            ha="center", va="center", fontsize=8.2, color=C_SLATE_DARK)
    ax.text(0.41, 0.700, "1 pos + 99 neg (eval)", ha="center", va="center", fontsize=7.8, color=C_BLUE_DARK)

    # Feature vector box
    draw_rect(ax, 0.53, 0.68, 0.44, 0.20, C_SLATE_LIGHT, C_SLATE_BORDER, lw=1.2, r=0.010)
    ax.text(0.55, 0.855, "PAIRWISE INTERACTION VECTOR (6-D INPUT)", fontsize=8.5, fontweight="bold", color=C_SLATE_MID)
    ax.text(0.75, 0.805, r"$\mathbf{h}(u, i) = \left[ z_{\mathrm{ALS}}, \; z_{\mathrm{BPR}}, \; z_{\mathrm{GCN}}, \; z_{\mathrm{txt}}, \; (z_{\mathrm{ALS}} - z_{\mathrm{GCN}}), \; (z_{\mathrm{ALS}} \cdot z_{\mathrm{txt}}) \right]^T \in \mathbb{R}^6$",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE_DARK)
    ax.text(0.75, 0.730, "Captured signals: Baseline CF + Graph Diffusion + Content Semantic + Discrepancy + Mutual Confirmation",
            ha="center", va="center", fontsize=7.8, color=C_SLATE_MID)

    draw_arrow(ax, (0.49, 0.78), (0.53, 0.78), color=C_SLATE_MID, lw=1.3)

    # ----------------- STAGE 2: Three Parallel Modules -----------------
    # Bifurcation from h(u,i) to:
    # 1. Linear Anchor (Top)
    # 2. Residual Delta (Middle)
    # 3. Adaptive Gate (Bottom)

    draw_ortho_arrow(ax, [(0.75, 0.68), (0.75, 0.63), (0.24, 0.63), (0.24, 0.54)], color=C_AMBER_MID, lw=1.3)
    draw_ortho_arrow(ax, [(0.75, 0.68), (0.75, 0.63), (0.24, 0.63), (0.24, 0.38)], color=C_BLUE_MID, lw=1.3)
    draw_ortho_arrow(ax, [(0.75, 0.68), (0.75, 0.63), (0.24, 0.63), (0.24, 0.20)], color=C_ROSE_MID, lw=1.3)

    # Branch 1: CF Linear Anchor
    draw_rect(ax, 0.28, 0.48, 0.36, 0.12, C_AMBER_LIGHT, C_AMBER_BORDER, lw=1.2, r=0.010)
    ax.text(0.30, 0.575, "1. LINEAR CF ANCHOR (THEORETICAL LOWER BOUND)", fontsize=8.5, fontweight="bold", color=C_AMBER_DARK)
    ax.text(0.46, 0.540, r"$s_{\mathrm{anchor}}(u,i) = a_{\mathrm{cf}} z_{\mathrm{cf}} + a_{\mathrm{gcn}} z_{\mathrm{gcn}} + a_{\mathrm{txt}} z_{\mathrm{txt}}$",
            ha="center", va="center", fontsize=9.2, color=C_SLATE_DARK)
    ax.text(0.46, 0.505, "Learned weights:  a_cf = 0.735  |  a_gcn = 0.499  |  a_txt = 0.299",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_AMBER_DARK)

    # Branch 2: Non-linear Residual Network Delta
    draw_rect(ax, 0.28, 0.32, 0.36, 0.12, C_BLUE_LIGHT, C_BLUE_BORDER, lw=1.2, r=0.010)
    ax.text(0.30, 0.415, "2. RESIDUAL CORRECTION NETWORK (Δ)", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK)
    ax.text(0.46, 0.380, r"$\Delta(u,i) = \mathrm{MLP}(\mathrm{Cross}_2(\mathbf{h})) \in \mathbb{R}^1$",
            ha="center", va="center", fontsize=9.2, color=C_SLATE_DARK)
    ax.text(0.46, 0.345, "DCN 2-layer (6→6) + MLP: 6 → 64 → 32 → 1 (ReLU, Dropout 0.1)",
            ha="center", va="center", fontsize=8.0, color=C_BLUE_DARK)

    # Branch 3: Adaptive Gating Mechanism
    draw_rect(ax, 0.28, 0.14, 0.36, 0.14, C_ROSE_LIGHT, C_ROSE_BORDER, lw=1.2, r=0.010)
    ax.text(0.30, 0.255, "3. ADAPTIVE PER-PAIR GATE g(u,i)", fontsize=8.5, fontweight="bold", color=C_ROSE_DARK)
    ax.text(0.46, 0.220, r"$g(u,i) = \sigma\left(\mathbf{w}_g^T \mathrm{ReLU}(\mathbf{W}_1 \mathbf{h} + \mathbf{b}_1) + b_g\right) \in (0, 1)$",
            ha="center", va="center", fontsize=9.2, color=C_SLATE_DARK)
    ax.text(0.46, 0.180, r"Initialized bias $b_g = -2.50 \Rightarrow g \approx 0.08$ at epoch 0",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_ROSE_DARK)
    ax.text(0.46, 0.155, "Controlled risk: gate opens only when residual reduces loss",
            ha="center", va="center", fontsize=7.5, color=C_SLATE_MID)

    # Multiplication operator g * Delta
    draw_op(ax, 0.72, 0.27, "x", radius=0.018, bg=C_ROSE_LIGHT, border=C_ROSE_MID, fg=C_ROSE_DARK, fs=11)
    ax.text(0.72, 0.235, r"Gated residual $g \cdot \Delta$", ha="center", va="center", fontsize=8.5, color=C_ROSE_DARK)

    # Arrows to multiplier
    draw_ortho_arrow(ax, [(0.64, 0.38), (0.72, 0.38), (0.72, 0.29)], color=C_BLUE_MID, lw=1.3)
    draw_ortho_arrow(ax, [(0.64, 0.21), (0.72, 0.21), (0.72, 0.25)], color=C_ROSE_MID, lw=1.3)

    # Sum operator Anchor + (g * Delta)
    draw_op(ax, 0.83, 0.43, "+", radius=0.020, bg=C_AMBER_LIGHT, border=C_AMBER_MID, fg=C_AMBER_DARK, fs=14)

    # Arrows to Adder
    draw_ortho_arrow(ax, [(0.64, 0.54), (0.83, 0.54), (0.83, 0.455)], color=C_AMBER_MID, lw=1.4)
    draw_ortho_arrow(ax, [(0.74, 0.27), (0.83, 0.27), (0.83, 0.405)], color=C_ROSE_MID, lw=1.4)

    # Final Score Box
    draw_rect(ax, 0.88, 0.35, 0.10, 0.16, C_TEAL_LIGHT, C_TEAL_BORDER, lw=1.3, r=0.010)
    ax.text(0.93, 0.480, "Final Score", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_TEAL_DARK)
    ax.text(0.93, 0.440, r"$\hat{s}(u,i)$", ha="center", va="center", fontsize=11, fontweight="bold", color=C_SLATE_DARK)
    ax.text(0.93, 0.395, "HR@10: 0.7983\nNDCG: 0.6374\nMRR: 0.5945", ha="center", va="center", fontsize=7.5, color=C_SLATE_MID)

    draw_arrow(ax, (0.852, 0.43), (0.88, 0.43), color=C_TEAL_MID, lw=1.4)

    # Footer note
    ax.text(0.50, 0.05,
            "Design Principle: Linear anchor prevents CF degradation; Adaptive gate isolates cold-start / sparse items;\n"
            "Residual mapping learns high-order interaction with minimal perturbation to established ranking.",
            ha="center", va="center", fontsize=8.2, style="italic", color=C_SLATE_MID)

    fig.tight_layout()
    png_path = OUT_DIR / "fig_6_2_rgh_nckh.png"
    svg_path = OUT_DIR / "fig_6_2_rgh_nckh.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path} and {svg_path}")

if __name__ == "__main__":
    make_early_fusion_nckh()
    make_rgh_nckh()
    print("All NCKH-grade diagrams generated successfully!")
