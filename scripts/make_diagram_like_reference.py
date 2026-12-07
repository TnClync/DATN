#!/usr/bin/env python3
"""
Generate publication-quality architecture diagram matching the exact style of the reference image:
- 5 numbered modular panels: 1. Model Inputs, 2. Retrieval Support, 3. Hybrid Backbone, 4. Prediction Head, 5. Output
- 3D isometric voxel/tensor slabs with grid lines and dimension annotations
- Detailed sub-block zoom-in container with residual/skip connections
- Notation/legend footer bar
- Academic color palette (soft pastels: blue, green, cream/amber, purple, mint)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- Reference-matched Palette -----------------
# Panels
P1_BG, P1_BORDER = "#EBF5FB", "#85C1E9"  # 1. Inputs (Blue)
P2_BG, P2_BORDER = "#EAFAF1", "#82E0AA"  # 2. Support (Green)
P3_BG, P3_BORDER = "#FEF9E7", "#F8C471"  # 3. Backbone (Cream/Gold)
P4_BG, P4_BORDER = "#F4ECF7", "#BB8FCE"  # 4. Prediction Head (Purple)
P5_BG, P5_BORDER = "#E8F8F5", "#76D7C4"  # 5. Output (Mint)

# Inner Block Colors
C_WHITE = "#FFFFFF"
C_SLATE_DARK = "#1C2833"
C_SLATE_MID = "#566573"
C_SLATE_LIGHT = "#EAEDED"

C_BLOCK_BLUE = "#D4E6F1"
C_BLOCK_BLUE_BORDER = "#5499C7"

C_BLOCK_PEACH = "#FDEBD0"
C_BLOCK_PEACH_BORDER = "#F5B041"

C_BLOCK_PURPLE = "#E8DAEF"
C_BLOCK_PURPLE_BORDER = "#A569BD"

C_BLOCK_GREEN = "#D5F5E3"
C_BLOCK_GREEN_BORDER = "#58D68D"

C_BLOCK_ROSE = "#FADBD8"
C_BLOCK_ROSE_BORDER = "#EC7063"

# 3D Tensor Colors
T_BLUE_F, T_BLUE_T, T_BLUE_R = "#5DADE2", "#AED6F1", "#2E86C1"
T_ROSE_F, T_ROSE_T, T_ROSE_R = "#EC7063", "#F5B7B1", "#CB4335"
T_TEAL_F, T_TEAL_T, T_TEAL_R = "#48C9B0", "#A3E4D7", "#16A085"
T_PURP_F, T_PURP_T, T_PURP_R = "#AF7AC5", "#D7BDE2", "#884EA0"
T_GOLD_F, T_GOLD_T, T_GOLD_R = "#F4D03F", "#F9E79F", "#D4AC0D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "text.color": C_SLATE_DARK,
    "savefig.dpi": 300,
})

def draw_panel(ax, x, y, w, h, title_num, title_text, bg, border, lw=1.4, r=10):
    # Main outer rounded container
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=bg, edgecolor=border, linewidth=lw, zorder=1)
    ax.add_patch(p)
    # Title
    t_full = f"{title_num}. {title_text}"
    ax.text(x + 12, y + h - 22, t_full, fontsize=12.5, fontweight="bold", color=C_SLATE_DARK, zorder=2)
    return p

def draw_card(ax, x, y, w, h, bg=C_WHITE, border="#BDC3C7", lw=1.0, r=6, z=3):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=bg, edgecolor=border, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p

def draw_tensor_3d(ax, x, y, w, h, d, fc_front, fc_top, fc_right, ec="#FFFFFF", nx=6, ny=3, nz=2, z=4):
    skew_x = d * 0.65
    skew_y = d * 0.45
    # Top face
    p_top = Polygon([(x, y+h), (x+w, y+h), (x+w+skew_x, y+h+skew_y), (x+skew_x, y+h+skew_y)],
                    facecolor=fc_top, edgecolor=ec, lw=0.7, zorder=z)
    # Right face
    p_right = Polygon([(x+w, y), (x+w+skew_x, y+skew_y), (x+w+skew_x, y+h+skew_y), (x+w, y+h)],
                      facecolor=fc_right, edgecolor=ec, lw=0.7, zorder=z)
    # Front face
    p_front = Polygon([(x, y), (x+w, y), (x+w, y+h), (x, y+h)],
                      facecolor=fc_front, edgecolor=ec, lw=0.7, zorder=z+1)
    
    ax.add_patch(p_top)
    ax.add_patch(p_right)
    ax.add_patch(p_front)

    # Grid lines on front face
    for i in range(1, nx):
        gx = x + i * (w / nx)
        ax.plot([gx, gx], [y, y+h], color=ec, lw=0.5, zorder=z+2)
    for j in range(1, ny):
        gy = y + j * (h / ny)
        ax.plot([x, x+w], [gy, gy], color=ec, lw=0.5, zorder=z+2)

    # Grid lines on top face
    for i in range(1, nx):
        gx = x + i * (w / nx)
        ax.plot([gx, gx+skew_x], [y+h, y+h+skew_y], color=ec, lw=0.5, zorder=z+2)
    for k in range(1, nz):
        sk = k * (skew_x / nz)
        sy = k * (skew_y / nz)
        ax.plot([x+sk, x+w+sk], [y+h+sy, y+h+sy], color=ec, lw=0.5, zorder=z+2)

    # Grid lines on right face
    for j in range(1, ny):
        gy = y + j * (h / ny)
        ax.plot([x+w, x+w+skew_x], [gy, gy+skew_y], color=ec, lw=0.5, zorder=z+2)
    for k in range(1, nz):
        sk = k * (skew_x / nz)
        sy = k * (skew_y / nz)
        ax.plot([x+w+sk, x+w+sk], [y+sy, y+h+sy], color=ec, lw=0.5, zorder=z+2)

def draw_arrow(ax, p1, p2, color=C_SLATE_MID, lw=1.2, ms=11, z=6):
    ax.annotate("", xy=p2, xycoords="data", xytext=p1, textcoords="data",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0,
                                capstyle="round", joinstyle="round"), zorder=z)

def draw_ortho(ax, pts, color=C_SLATE_MID, lw=1.2, ms=11, z=6):
    for i in range(len(pts)-2):
        ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], color=color, lw=lw, zorder=z)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)

def build_diagram():
    fig, ax = plt.subplots(figsize=(19, 12.5))
    ax.set_xlim(0, 1900)
    ax.set_ylim(0, 1250)
    ax.axis("off")

    # ----------------- Top Header (Title) -----------------
    ax.text(950, 1215, "Deep & Cross Hybrid Recommender (Early Fusion V3 / Proposed Model)",
            ha="center", va="center", fontsize=19, fontweight="bold", color="#111827")
    ax.text(950, 1185, "for Large-Scale E-Commerce Product Recommendation (Amazon implicit feedback, 2.46M items)",
            ha="center", va="center", fontsize=12.5, color="#4B5563")

    # =========================================================================
    # PANEL 1: Model Inputs (Left column top)
    # =========================================================================
    draw_panel(ax, 30, 440, 370, 715, "1", "Model Inputs", P1_BG, P1_BORDER)

    # Input 1: ALS CF Factors
    draw_card(ax, 48, 980, 334, 138, bg=C_WHITE, border=P1_BORDER)
    ax.text(60, 1100, "ALS collaborative factors", fontsize=10.5, fontweight="bold", color=C_SLATE_DARK)
    ax.text(310, 1100, r"$\mathbf{X}_{\mathrm{ALS}}$", fontsize=12, fontweight="bold", color="#1E3A8A")
    ax.text(60, 1083, "[B, 64]  (User 32-d || Item 32-d)", fontsize=9.5, color=C_SLATE_MID)
    draw_tensor_3d(ax, 160, 1005, 140, 48, 30, T_BLUE_F, T_BLUE_T, T_BLUE_R, nx=7, ny=3, nz=2)
    ax.text(80, 1025, "64\n(CF latent)", fontsize=8, ha="center", color=C_SLATE_MID)
    ax.plot([115, 150], [1028, 1028], color=C_SLATE_MID, lw=0.8)
    ax.text(230, 990, "32 + 32 (u, i)", fontsize=8, ha="center", color=C_SLATE_MID)

    # Input 2: BPR Pairwise Factors
    draw_card(ax, 48, 830, 334, 138, bg=C_WHITE, border=P1_BORDER)
    ax.text(60, 950, "BPR ranking factors", fontsize=10.5, fontweight="bold", color=C_SLATE_DARK)
    ax.text(310, 950, r"$\mathbf{X}_{\mathrm{BPR}}$", fontsize=12, fontweight="bold", color="#B91C1C")
    ax.text(60, 933, "[B, 64]  (Pairwise preference)", fontsize=9.5, color=C_SLATE_MID)
    draw_tensor_3d(ax, 160, 855, 140, 48, 30, T_ROSE_F, T_ROSE_T, T_ROSE_R, nx=7, ny=3, nz=2)
    ax.text(80, 875, "64\n(BPR latent)", fontsize=8, ha="center", color=C_SLATE_MID)
    ax.plot([115, 150], [878, 878], color=C_SLATE_MID, lw=0.8)
    ax.text(230, 840, "32 + 32 (u, i)", fontsize=8, ha="center", color=C_SLATE_MID)

    # Input 3: SBERT v2 Text Profiles
    draw_card(ax, 48, 680, 334, 138, bg=C_WHITE, border=P1_BORDER)
    ax.text(60, 800, "SBERT semantic text profiles", fontsize=10.5, fontweight="bold", color=C_SLATE_DARK)
    ax.text(310, 800, r"$\mathbf{X}_{\mathrm{TXT}}$", fontsize=12, fontweight="bold", color="#047857")
    ax.text(60, 783, "[B, 1536]  (768 user || 768 item)", fontsize=9.5, color=C_SLATE_MID)
    draw_tensor_3d(ax, 160, 705, 140, 48, 30, T_TEAL_F, T_TEAL_T, T_TEAL_R, nx=8, ny=3, nz=2)
    ax.text(80, 725, "1,536\n(SBERT)", fontsize=8, ha="center", color=C_SLATE_MID)
    ax.plot([115, 150], [728, 728], color=C_SLATE_MID, lw=0.8)
    ax.text(230, 690, "768 + 768 (mean-hist, meta)", fontsize=8, ha="center", color=C_SLATE_MID)

    # Input 4: Z-scores & Context Features
    draw_card(ax, 48, 530, 334, 138, bg=C_WHITE, border=P1_BORDER)
    ax.text(60, 650, "Z-scores & context features", fontsize=10.5, fontweight="bold", color=C_SLATE_DARK)
    ax.text(310, 650, r"$\mathbf{C}_{\mathrm{ctx}}$", fontsize=12, fontweight="bold", color="#7C3AED")
    ax.text(60, 633, r"[B, 5]  ($z_{\mathrm{cf}}, z_{\mathrm{bpr}}, z_{\mathrm{txt}}, \mathrm{pop}, \mathrm{hist}$)", fontsize=9.5, color=C_SLATE_MID)
    draw_tensor_3d(ax, 180, 555, 110, 45, 25, T_PURP_F, T_PURP_T, T_PURP_R, nx=5, ny=2, nz=2)
    ax.text(85, 575, "5 channels\n(per-user norm)", fontsize=8, ha="center", color=C_SLATE_MID)
    ax.plot([135, 170], [578, 578], color=C_SLATE_MID, lw=0.8)

    # Task Box (dashed capsule)
    p_task = FancyBboxPatch((48, 455), 334, 55, boxstyle="round,pad=0,rounding_size=6",
                            facecolor="#F0F9FF", edgecolor="#0284C7", linestyle="--", linewidth=1.1, zorder=3)
    ax.add_patch(p_task)
    ax.text(215, 487, "Task: Personalized Top-K Recommendation", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0369A1", zorder=4)
    ax.text(215, 469, "Rank positive vs. 99 random/hard negative candidates", ha="center", va="center", fontsize=8.5, color="#0284C7", zorder=4)

    # =========================================================================
    # PANEL 2: Candidate Retrieval Support (Left column bottom)
    # =========================================================================
    draw_panel(ax, 30, 75, 370, 345, "2", "Multi-Source Retrieval Support", P2_BG, P2_BORDER)

    draw_card(ax, 48, 235, 334, 150, bg=C_WHITE, border=P2_BORDER)
    ax.text(60, 365, "Stage 1 — Multi-Branch ANN Retrieval", fontsize=10, fontweight="bold", color=C_SLATE_DARK)
    
    # 4 sub badges
    branches = [
        ("ALS CF (implicit)", "Top-60", "#DBEAFE", "#1E40AF"),
        ("LightGCN (graph)", "Top-60", "#DCFCE7", "#166534"),
        ("SBERT v2 (content)", "Top-60", "#E0E7FF", "#3730A3"),
        ("Item Popularity", "Top-15", "#FEF3C7", "#92400E"),
    ]
    for b_idx, (b_name, b_top, b_bg, b_fg) in enumerate(branches):
        bx = 58 + (b_idx % 2) * 160
        by = 312 - (b_idx // 2) * 38
        p_b = FancyBboxPatch((bx, by), 150, 30, boxstyle="round,pad=0,rounding_size=4",
                             facecolor=b_bg, edgecolor="none", zorder=4)
        ax.add_patch(p_b)
        ax.text(bx + 8, by + 15, b_name, va="center", fontsize=8.5, fontweight="bold", color=b_fg, zorder=5)
        ax.text(bx + 142, by + 15, b_top, ha="right", va="center", fontsize=8.2, color=b_fg, zorder=5)

    ax.text(215, 252, r"Union $\mathcal{U} = \mathrm{Top60(ALS)} \cup \mathrm{Top60(GCN)} \cup \mathrm{Top60(TXT)} \cup \mathrm{Top15(POP)}$",
            ha="center", va="center", fontsize=8.2, color=C_SLATE_MID)

    # Normalization & Union card
    draw_card(ax, 48, 92, 334, 130, bg=C_WHITE, border=P2_BORDER)
    ax.text(60, 202, "Per-User Z-Score Normalization", fontsize=10, fontweight="bold", color=C_SLATE_DARK)
    ax.text(215, 172, r"$z_{k}(u, i) = \frac{s_k(u, i) - \mu_u}{\sigma_u + \epsilon}$",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#059669")
    ax.text(215, 142, "Aligns dynamic ranges across CF, Graph, and Semantic signals",
            ha="center", va="center", fontsize=8.2, color=C_SLATE_MID)
    ax.text(215, 115, r"Output Support: $\mathbf{Z} \in \mathbb{R}^{B \times 4}$, Deduped $|\mathcal{U}| \approx 140 - 220$",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#166534")

    # Connect Panel 1 & 2 to Backbone (Panel 3)
    draw_arrow(ax, (382, 1049), (430, 1049), color="#2563EB", lw=2.0)
    ax.text(405, 1060, r"$\mathbf{X}_{\mathrm{ALS}}$", fontsize=9.5, fontweight="bold", color="#2563EB", ha="center")

    draw_arrow(ax, (382, 899), (430, 899), color="#DC2626", lw=2.0)
    ax.text(405, 910, r"$\mathbf{X}_{\mathrm{BPR}}$", fontsize=9.5, fontweight="bold", color="#DC2626", ha="center")

    draw_arrow(ax, (382, 749), (430, 749), color="#059669", lw=2.0)
    ax.text(405, 760, r"$\mathbf{X}_{\mathrm{TXT}}$", fontsize=9.5, fontweight="bold", color="#059669", ha="center")

    draw_arrow(ax, (382, 599), (430, 599), color="#7C3AED", lw=2.0)
    ax.text(405, 610, r"$\mathbf{C}_{\mathrm{ctx}}$", fontsize=9.5, fontweight="bold", color="#7C3AED", ha="center")

    draw_ortho(ax, [(382, 160), (410, 160), (410, 520), (430, 520)], color="#059669", lw=1.6)
    ax.text(410, 340, r"$\mathbf{Z}$ (support)", fontsize=9, fontweight="bold", color="#059669", rotation=90, va="center", ha="right")

    # =========================================================================
    # PANEL 3: Deep & Cross Hybrid Backbone (Center main panel)
    # =========================================================================
    draw_panel(ax, 430, 75, 930, 1080, "3", "Deep & Cross Hybrid Backbone", P3_BG, P3_BORDER)

    # Input projection & fusion box
    draw_card(ax, 452, 600, 125, 480, bg=C_BLOCK_BLUE, border=C_BLOCK_BLUE_BORDER, lw=1.2, r=8)
    ax.text(514, 1040, "Input\nprojection\n& multi-modal\nfusion", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E3A8A")
    
    # Sub-chips in input projection
    chips = ["L2 Embedding\nnormalization", "Feature\nconcatenation", "1,669-d\nDense\nprojection"]
    for ci, ctext in enumerate(chips):
        cy = 890 - ci * 85
        p_c = FancyBboxPatch((462, cy), 105, 55, boxstyle="round,pad=0,rounding_size=5",
                             facecolor=C_WHITE, edgecolor=C_BLOCK_BLUE_BORDER, lw=0.9, zorder=4)
        ax.add_patch(p_c)
        ax.text(514, cy + 27, ctext, ha="center", va="center", fontsize=8.5, color="#1E3A8A", zorder=5)

    ax.text(514, 630, r"$\mathbf{x}_0 \in \mathbb{R}^{1669}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E3A8A")
    draw_arrow(ax, (577, 850), (615, 850), color="#1E3A8A", lw=2.2)
    ax.text(596, 863, r"$\mathbf{x}_0$", fontsize=11, fontweight="bold", color="#1E3A8A", ha="center")

    # Six Backbone Blocks
    # Block 1 to 3: Cross Layers (Orders 1, 2, 3)
    # Block 4 to 6: Deep Representation Layers
    b_width = 105
    b_height = 360
    b_gap = 18
    b_start_x = 615
    b_start_y = 660

    block_info = [
        ("Block 1", "Cross order 1", "W₀ · x₀", T_BLUE_F, "#1E40AF"),
        ("Block 2", "Cross order 2", "W₁ · x₁", T_BLUE_F, "#1E40AF"),
        ("Block 3", "Cross order 3", "W₂ · x₂", T_BLUE_F, "#1E40AF"),
        ("Block 4", "Dense 512", "ReLU / Drop 0.2", T_ROSE_F, "#B91C1C"),
        ("Block 5", "Dense 256", "ReLU / Drop 0.1", T_ROSE_F, "#B91C1C"),
        ("Block 6", "Dense 128", "ReLU / Linear", T_ROSE_F, "#B91C1C"),
    ]

    for bi, (b_title, b_sub, b_bot, b_color, b_fg) in enumerate(block_info):
        cur_bx = b_start_x + bi * (b_width + b_gap)
        draw_card(ax, cur_bx, b_start_y, b_width, b_height, bg=C_BLOCK_PEACH, border=C_BLOCK_PEACH_BORDER, lw=1.2, r=8)
        ax.text(cur_bx + b_width/2, b_start_y + b_height - 22, b_title, ha="center", va="center", fontsize=10, fontweight="bold", color=C_SLATE_DARK)
        ax.text(cur_bx + b_width/2, b_start_y + b_height - 38, f"({b_sub})", ha="center", va="center", fontsize=7.8, color=C_SLATE_MID)

        # Micro architecture inside block
        p_m1 = FancyBboxPatch((cur_bx + 12, b_start_y + 240), b_width - 24, 40,
                              boxstyle="round,pad=0,rounding_size=4", facecolor=C_WHITE, edgecolor="#D5D8DC", lw=0.8, zorder=4)
        ax.add_patch(p_m1)
        ax.text(cur_bx + b_width/2, b_start_y + 260, "Feature map", ha="center", va="center", fontsize=7.5, color=C_SLATE_MID, zorder=5)

        # Middle node (circle operator or icon)
        c_node = Circle((cur_bx + b_width/2, b_start_y + 175), 20, facecolor=C_WHITE, edgecolor=b_fg, lw=1.2, zorder=4)
        ax.add_patch(c_node)
        sym = r"$\odot$" if bi < 3 else r"$\mathbf{W}$"
        ax.text(cur_bx + b_width/2, b_start_y + 175, sym, ha="center", va="center", fontsize=12, fontweight="bold", color=b_fg, zorder=5)

        p_m2 = FancyBboxPatch((cur_bx + 12, b_start_y + 70), b_width - 24, 40,
                              boxstyle="round,pad=0,rounding_size=4", facecolor=C_WHITE, edgecolor="#D5D8DC", lw=0.8, zorder=4)
        ax.add_patch(p_m2)
        ax.text(cur_bx + b_width/2, b_start_y + 90, b_bot, ha="center", va="center", fontsize=7.5, color=b_fg, fontweight="bold", zorder=5)

        # Internal block connector lines
        ax.plot([cur_bx + b_width/2, cur_bx + b_width/2], [b_start_y + 240, b_start_y + 195], color=C_SLATE_MID, lw=0.9, zorder=4)
        ax.plot([cur_bx + b_width/2, cur_bx + b_width/2], [b_start_y + 155, b_start_y + 110], color=C_SLATE_MID, lw=0.9, zorder=4)

        # Horizontal arrow between blocks
        if bi < 5:
            next_bx = cur_bx + b_width + b_gap
            draw_arrow(ax, (cur_bx + b_width, b_start_y + 175), (next_bx, b_start_y + 175), color=C_SLATE_DARK, lw=1.5)

        # Skip arrow down to Skip Aggregation
        draw_arrow(ax, (cur_bx + b_width/2, b_start_y), (cur_bx + b_width/2, 570), color=C_SLATE_MID, lw=1.1)
        ax.text(cur_bx + b_width/2 + 10, 600, f"$S_{bi+1}$", fontsize=8.5, fontweight="bold", color=C_SLATE_MID)

    # Skip Aggregation Box
    draw_card(ax, 640, 520, 680, 50, bg=C_BLOCK_PURPLE, border=C_BLOCK_PURPLE_BORDER, lw=1.2, r=8)
    ax.text(980, 552, "Cross-Stream Skip Aggregation", ha="center", va="center", fontsize=11, fontweight="bold", color="#6B21A8")
    ax.text(980, 533, "(concatenate cross & deep representations + 1 × 1 projection / mean readout)",
            ha="center", va="center", fontsize=8.5, color="#7E22CE")

    # Arrow from Skip Aggregation to Prediction Head
    draw_arrow(ax, (1320, 545), (1380, 545), color="#6B21A8", lw=2.2)
    ax.text(1350, 560, r"$H_{\mathrm{skip}}$", fontsize=11, fontweight="bold", color="#6B21A8", ha="center")

    # =========================================================================
    # DETAILED ZOOM-IN CONTAINER (Bottom of Panel 3)
    # =========================================================================
    p_zoom = FancyBboxPatch((452, 95), 888, 385, boxstyle="round,pad=0,rounding_size=10",
                            facecolor="#FFFDF7", edgecolor="#E67E22", linestyle="--", linewidth=1.3, zorder=2)
    ax.add_patch(p_zoom)
    ax.text(475, 458, "Detailed structure of a DCN-V2 Feature Cross Block (e.g., Block k)",
            fontsize=11, fontweight="bold", color="#B45309", zorder=3)

    # Zoom-in: Left side Causal / Interaction Conv
    draw_card(ax, 480, 240, 260, 160, bg="#E0F2FE", border="#38BDF8", lw=1.1, r=8)
    ax.text(610, 380, "Explicit Feature Cross Unit", ha="center", va="center", fontsize=10, fontweight="bold", color="#0369A1")
    
    # Mathematical tensor equation inside
    ax.text(610, 345, r"$\mathbf{x}_k = \mathbf{x}_0 \odot (\mathbf{W}_{k-1} \mathbf{x}_{k-1}) + \mathbf{x}_{k-1}$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0C4A6E")
    ax.text(610, 305, r"$\mathbf{W}_{k-1} \in \mathbb{R}^{1669 \times 1669}$ (without bias)",
            ha="center", va="center", fontsize=8.5, color=C_SLATE_MID)
    ax.text(610, 275, r"Element-wise gate: $\tanh(\cdot) \odot \sigma(\cdot)$",
            ha="center", va="center", fontsize=8.5, color="#0284C7")

    # Zoom-in: Right side Graph Diffusion / Semantic Interaction
    draw_card(ax, 780, 240, 260, 160, bg="#DCFCE7", border="#4ADE80", lw=1.1, r=8)
    ax.text(910, 380, "Interaction & Semantic Fusion", ha="center", va="center", fontsize=10, fontweight="bold", color="#15803D")
    
    # Graph icons
    cg1 = Circle((870, 320), 18, facecolor=C_WHITE, edgecolor="#16A34A", lw=1.2, zorder=5)
    cg2 = Circle((950, 320), 18, facecolor=C_WHITE, edgecolor="#0D9488", lw=1.2, zorder=5)
    ax.add_patch(cg1); ax.add_patch(cg2)
    ax.text(870, 320, r"$A_{\mathrm{cf}}$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#16A34A", zorder=6)
    ax.text(950, 320, r"$A_{\mathrm{txt}}$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0D9488", zorder=6)
    ax.plot([888, 932], [320, 320], color="#16A34A", lw=1.2, zorder=5)
    ax.text(910, 275, "K-step neighbor diffusion + SBERT cosine", ha="center", va="center", fontsize=8.2, color="#166534")

    # Arrow from Cross Unit to Interaction
    draw_arrow(ax, (740, 320), (780, 320), color=C_SLATE_DARK, lw=1.5)

    # Sum circle in zoom-in
    c_add = Circle((1100, 320), 22, facecolor=C_WHITE, edgecolor=C_SLATE_DARK, lw=1.4, zorder=5)
    ax.add_patch(c_add)
    ax.text(1100, 320, "+", ha="center", va="center", fontsize=16, fontweight="bold", color=C_SLATE_DARK, zorder=6)

    draw_arrow(ax, (1040, 320), (1078, 320), color=C_SLATE_DARK, lw=1.5)

    # Output from Sum
    draw_arrow(ax, (1122, 320), (1190, 320), color=C_SLATE_DARK, lw=1.8)
    ax.text(1215, 320, r"$H_k$", fontsize=12, fontweight="bold", color=C_SLATE_DARK, va="center")

    # Input line H_{k-1}
    draw_arrow(ax, (470, 320), (480, 320), color=C_SLATE_DARK, lw=1.8)
    ax.text(460, 320, r"$H_{k-1}$", fontsize=11, fontweight="bold", color=C_SLATE_DARK, va="center", ha="right")

    # Residual Connection (bottom line)
    draw_card(ax, 820, 135, 180, 48, bg=C_BLOCK_ROSE, border=C_BLOCK_ROSE_BORDER, lw=1.1, r=6)
    ax.text(910, 159, "Residual connection\n(identity / 1 × 1 projection)", ha="center", va="center", fontsize=8.5, color="#991B1B")

    # Skip Connection (bottom line)
    draw_card(ax, 540, 135, 180, 48, bg=C_BLOCK_BLUE, border=C_BLOCK_BLUE_BORDER, lw=1.1, r=6)
    ax.text(630, 159, "Skip connection\n(1 × 1 projection)", ha="center", va="center", fontsize=8.5, color="#1E3A8A")

    # Path from H_{k-1} branching down to Skip & Residual
    draw_ortho(ax, [(475, 320), (475, 159), (540, 159)], color=C_SLATE_MID, lw=1.2)
    draw_arrow(ax, (720, 159), (820, 159), color=C_SLATE_MID, lw=1.2)
    draw_ortho(ax, [(1000, 159), (1100, 159), (1100, 298)], color=C_SLATE_MID, lw=1.2)

    # Down arrow from Skip to S_k
    draw_arrow(ax, (630, 135), (630, 105), color=C_SLATE_MID, lw=1.2)
    ax.text(645, 110, r"$S_k$ (to skip aggregation)", fontsize=8.5, color=C_SLATE_MID, va="center")

    # =========================================================================
    # PANEL 4: Prediction Head (Right column)
    # =========================================================================
    draw_panel(ax, 1380, 195, 305, 960, "4", "Prediction Head", P4_BG, P4_BORDER)

    # Prediction Head Sub-container
    draw_card(ax, 1395, 215, 275, 915, bg=C_WHITE, border=P4_BORDER, lw=1.2, r=8)
    ax.text(1532, 1105, "Inputs to prediction Head", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#5B21B6")

    # Stack item 1: Aggregated skip representation
    draw_card(ax, 1410, 1010, 245, 75, bg=C_BLOCK_PURPLE, border=C_BLOCK_PURPLE_BORDER, lw=1.0, r=6)
    ax.text(1532, 1057, "Aggregated skip\nrepresentation", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#4C1D95")
    ax.text(1532, 1032, r"$H_{\mathrm{skip}}$ (from 6 blocks)", ha="center", va="center", fontsize=8.5, color="#6D28D9")

    # Stack item 2: Target-item text features
    draw_card(ax, 1410, 915, 245, 75, bg=C_BLOCK_GREEN, border=C_BLOCK_GREEN_BORDER, lw=1.0, r=6)
    ax.text(1532, 962, "Target-item content\nfeatures", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#065F46")
    ax.text(1532, 937, r"$\mathbf{v}_{\mathrm{txt}}$ [B, 768]", ha="center", va="center", fontsize=8.5, color="#047857")

    # Stack item 3: Context & Z-score features
    draw_card(ax, 1410, 820, 245, 75, bg=C_BLOCK_PEACH, border=C_BLOCK_PEACH_BORDER, lw=1.0, r=6)
    ax.text(1532, 867, "Context & interaction\nstatistics", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#92400E")
    ax.text(1532, 842, r"$\mathbf{Z}$ [B, 5]", ha="center", va="center", fontsize=8.5, color="#B45309")

    # Inter-stack downward arrows
    draw_arrow(ax, (1532, 1010), (1532, 990), color=C_SLATE_MID, lw=1.2)
    draw_arrow(ax, (1532, 915), (1532, 895), color=C_SLATE_MID, lw=1.2)
    draw_arrow(ax, (1532, 820), (1532, 775), color=C_SLATE_MID, lw=1.2)

    # Feature Fusion card
    draw_card(ax, 1410, 700, 245, 65, bg="#E0F2FE", border="#38BDF8", lw=1.1, r=6)
    ax.text(1532, 742, "Feature fusion", ha="center", va="center", fontsize=10, fontweight="bold", color="#0369A1")
    ax.text(1532, 720, "(concatenate + linear layer)", ha="center", va="center", fontsize=8.5, color="#0284C7")
    draw_arrow(ax, (1532, 700), (1532, 655), color=C_SLATE_MID, lw=1.2)

    # MLP / Scoring head
    draw_card(ax, 1410, 580, 245, 65, bg=C_BLOCK_PURPLE, border=C_BLOCK_PURPLE_BORDER, lw=1.1, r=6)
    ax.text(1532, 622, "MLP / ranking head", ha="center", va="center", fontsize=10, fontweight="bold", color="#5B21B6")
    ax.text(1532, 600, "(Dense 128 → 1 + ReLU)", ha="center", va="center", fontsize=8.5, color="#6D28D9")
    draw_arrow(ax, (1532, 580), (1532, 535), color=C_SLATE_MID, lw=1.2)

    # Residual refinement
    draw_card(ax, 1410, 460, 245, 65, bg=C_BLOCK_ROSE, border=C_BLOCK_ROSE_BORDER, lw=1.1, r=6)
    ax.text(1532, 502, "Residual refinement", ha="center", va="center", fontsize=10, fontweight="bold", color="#991B1B")
    ax.text(1532, 480, r"(add cross term $\bar{x}_{\mathrm{cross}}$)", ha="center", va="center", fontsize=8.5, color="#DC2626")
    draw_arrow(ax, (1532, 460), (1532, 415), color=C_SLATE_MID, lw=1.2)

    # Listwise Softmax Loss Box
    draw_card(ax, 1410, 240, 245, 165, bg="#FEF2F2", border="#EF4444", lw=1.2, r=6)
    ax.text(1532, 380, "Listwise Loss Function", ha="center", va="center", fontsize=10, fontweight="bold", color="#991B1B")
    ax.text(1532, 345, r"$\mathcal{L} = -\log \frac{e^{\hat{s}(i^+)/\tau}}{\sum_{j} e^{\hat{s}(j)/\tau}}$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#B91C1C")
    ax.text(1532, 305, r"Temperature $\tau = 0.20$", ha="center", va="center", fontsize=8.5, color="#7F1D1D")
    ax.text(1532, 280, "Sampled Softmax over", ha="center", va="center", fontsize=8.2, color=C_SLATE_MID)
    ax.text(1532, 260, "1 pos + 40 negative items", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#991B1B")

    # =========================================================================
    # PANEL 5: Output (Far Right)
    # =========================================================================
    draw_panel(ax, 1705, 415, 170, 520, "5", "Output", P5_BG, P5_BORDER)

    draw_card(ax, 1718, 435, 144, 475, bg=C_WHITE, border=P5_BORDER, lw=1.2, r=8)
    ax.text(1790, 885, "Next-item\nrecommendation\nranking", ha="center", va="center", fontsize=10, fontweight="bold", color="#065F46")
    ax.text(1790, 830, r"$\hat{\mathbf{Y}}$", fontsize=16, fontweight="bold", color="#059669", ha="center")
    ax.text(1790, 805, "[B, 10]", fontsize=9.5, color=C_SLATE_MID, ha="center")

    # 3D Ranked items stack (10 gold blocks)
    draw_tensor_3d(ax, 1735, 710, 110, 42, 24, T_GOLD_F, T_GOLD_T, T_GOLD_R, nx=5, ny=2, nz=2)
    ax.text(1790, 680, "Top-10 Catalog Items\n(Ranked list)", ha="center", va="center", fontsize=8.2, color=C_SLATE_DARK)

    # Metric tags
    p_m1 = FancyBboxPatch((1728, 590), 124, 34, boxstyle="round,pad=0,rounding_size=4", facecolor="#DCFCE7", edgecolor="none", zorder=4)
    ax.add_patch(p_m1)
    ax.text(1790, 607, "Recall@10: 0.9004", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#166534", zorder=5)

    p_m2 = FancyBboxPatch((1728, 545), 124, 34, boxstyle="round,pad=0,rounding_size=4", facecolor="#E0E7FF", edgecolor="none", zorder=4)
    ax.add_patch(p_m2)
    ax.text(1790, 562, "NDCG@10: 0.7305", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#3730A3", zorder=5)

    p_m3 = FancyBboxPatch((1728, 500), 124, 34, boxstyle="round,pad=0,rounding_size=4", facecolor="#FEF3C7", edgecolor="none", zorder=4)
    ax.add_patch(p_m3)
    ax.text(1790, 517, "MRR: 0.6819", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400E", zorder=5)

    ax.text(1790, 460, "Top recommendation\nat serving time", ha="center", va="center", fontsize=8, style="italic", color=C_SLATE_MID)

    # Arrow from Prediction Head to Output
    draw_arrow(ax, (1670, 675), (1718, 675), color="#059669", lw=2.2)

    # =========================================================================
    # NOTATION / LEGEND FOOTER BAR
    # =========================================================================
    draw_card(ax, 350, 18, 1200, 42, bg="#F9FAFB", border="#D1D5DB", lw=1.0, r=6)
    legend_text = (
        r"$\mathbf{B}$: batch size   $\vert$   "
        r"$\mathbf{D} = 1669$: input feature dimension   $\vert$   "
        r"$\mathbf{2.46M}$: item catalog   $\vert$   "
        r"$\mathbf{64\text{-}d}$: CF latent space   $\vert$   "
        r"$\mathbf{768\text{-}d}$: SBERT text representation   $\vert$   "
        r"$\tau = 0.20$: listwise softmax temperature   $\vert$   "
        r"$\mathbf{1+99}$: evaluation protocol"
    )
    ax.text(950, 39, legend_text, ha="center", va="center", fontsize=9.2, color="#374151")

    fig.tight_layout()
    out_png = OUT_DIR / "fig_architecture_paper_like_ref.png"
    out_svg = OUT_DIR / "fig_architecture_paper_like_ref.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated successfully:\n  PNG: {out_png}\n  SVG: {out_svg}")

if __name__ == "__main__":
    build_diagram()
