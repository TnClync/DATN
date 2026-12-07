#!/usr/bin/env python3
"""
Visual Neural Network Architecture Diagram for Deep Hybrid Recommender (Early Fusion V3).
Inspired by top recommender papers (DeepFM IJCAI 2017, DCN-V2 WWW 2021, DIN KDD 2018):
- Visual Segmented Embedding Vectors (Fields: User CF, Item CF, BPR, SBERT Text, Context)
- Visual Neural Network MLP with actual neurons (circles) and dense synaptic connections
- Visual DCN-V2 Explicit Cross Mechanism with matrix grid, Hadamard product, and skip loops
- Visual Softmax Probability Curve and Ranked Item Bars
- Beautiful, clean, publication-grade aesthetics (Zero AI text bloat, 100% visual intuition)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colors
C_WHITE = "#FFFFFF"
C_LINE = "#334155"         # Slate-700
C_LINE_MUTED = "#94A3B8"   # Slate-400
C_LINE_LIGHT = "#E2E8F0"   # Slate-200

# Stream A (Cross Network - Violet/Purple)
C_CROSS_FILL = "#F5F3FF"
C_CROSS_BORDER = "#8B5CF6"
C_CROSS_NODE = "#A78BFA"
C_CROSS_DARK = "#5B21B6"

# Stream B (Deep MLP - Blue/Indigo)
C_DEEP_FILL = "#EFF6FF"
C_DEEP_BORDER = "#3B82F6"
C_DEEP_NODE = "#60A5FA"
C_DEEP_DARK = "#1E40AF"

# Embeddings (Multi-field colors)
C_EMB_CF = "#DBEAFE"       # Blue (ALS)
C_EMB_BPR = "#E0E7FF"      # Indigo (BPR)
C_EMB_TXT = "#D1FAE5"      # Emerald (SBERT)
C_EMB_CTX = "#FEF3C7"      # Amber (Context)

# Operators
C_OP_FILL = "#FFFBEB"
C_OP_BORDER = "#D97706"
C_OP_TEXT = "#92400E"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "figure.facecolor": C_WHITE,
    "axes.facecolor": C_WHITE,
    "text.color": "#0F172A",
    "savefig.dpi": 300,
})

def draw_rect(ax, x, y, w, h, bg=C_WHITE, border=C_LINE, lw=1.0, r=4, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=bg, edgecolor=border, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p

def draw_op(ax, x, y, text, radius=18, bg=C_OP_FILL, border=C_OP_BORDER, fg=C_OP_TEXT, fs=15, z=5):
    c = Circle((x, y), radius, facecolor=bg, edgecolor=border, linewidth=1.2, zorder=z)
    ax.add_patch(c)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=fg, zorder=z+1)

def draw_arrow(ax, p1, p2, color=C_LINE, lw=1.2, ms=11, z=4):
    ax.annotate("", xy=p2, xycoords="data", xytext=p1, textcoords="data",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0,
                                capstyle="round", joinstyle="round"), zorder=z)

def draw_ortho(ax, pts, color=C_LINE, lw=1.2, ms=11, z=4):
    for i in range(len(pts)-2):
        ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], color=color, lw=lw, zorder=z)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)

def draw_vector_cells(ax, x, y, w, h, n_cells, fc, ec=C_LINE, lw=0.8, z=3):
    cw = w / n_cells
    for i in range(n_cells):
        r = Rectangle((x + i*cw, y), cw, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        ax.add_patch(r)

def build_visual_diagram():
    fig, ax = plt.subplots(figsize=(19, 13))
    ax.set_xlim(0, 1900)
    ax.set_ylim(0, 1300)
    ax.axis("off")

    # =========================================================================
    # 1. BOTTOM: MULTI-FIELD EMBEDDING LAYER (y: 60 -> 260)
    # =========================================================================
    draw_rect(ax, 50, 50, 1800, 210, bg="#F8FAFC", border=C_LINE_LIGHT, lw=1.0, r=8, z=1)
    ax.text(70, 235, "Layer 1: Multi-Modal Feature Embedding Layer", fontsize=12, fontweight="bold", color="#0F172A")
    ax.text(1830, 235, r"Embedding Dimension $D = 1669$", ha="right", fontsize=11, fontweight="bold", color="#1E40AF")

    # Fields list: (Title, Subtext, Shape, Cells, Color, X_pos, Width)
    fields = [
        ("User ALS", r"$\mathbf{u}_{\mathrm{ALS}}$", "32-d", 4, C_EMB_CF, 70, 160),
        ("Item ALS", r"$\mathbf{v}_{\mathrm{ALS}}$", "32-d", 4, C_EMB_CF, 260, 160),
        ("User BPR", r"$\mathbf{u}_{\mathrm{BPR}}$", "32-d", 4, C_EMB_BPR, 450, 160),
        ("Item BPR", r"$\mathbf{v}_{\mathrm{BPR}}$", "32-d", 4, C_EMB_BPR, 640, 160),
        ("User SBERT Profile", r"$\mathbf{u}_{\mathrm{txt}}$ (Mean)", "768-d", 8, C_EMB_TXT, 830, 310),
        ("Item SBERT Metadata", r"$\mathbf{v}_{\mathrm{txt}}$ (Title+Desc)", "768-d", 8, C_EMB_TXT, 1170, 310),
        ("Context / Z-Scores", r"$\mathbf{c}_{\mathrm{ctx}} = [z, \mathrm{pop}]$", "5-d", 3, C_EMB_CTX, 1510, 320),
    ]

    for title, formula, dim_str, nc, fc, fx, fw in fields:
        draw_rect(ax, fx, 75, fw, 140, bg=C_WHITE, border=C_LINE, lw=1.0, r=6, z=2)
        ax.text(fx + fw/2, 198, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#1E293B")
        ax.text(fx + fw/2, 168, formula, ha="center", va="center", fontsize=8.8, color="#0F172A")
        # Visual segmented vector bar
        draw_vector_cells(ax, fx + 15, 110, fw - 30, 28, nc, fc, ec=C_LINE, lw=0.7, z=3)
        ax.text(fx + fw/2, 90, dim_str, ha="center", va="center", fontsize=8.5, color="#64748B", fontweight="bold")
        # Arrow pointing up to concat
        draw_arrow(ax, (fx + fw/2, 215), (fx + fw/2, 280), color="#64748B", lw=1.0)

    # =========================================================================
    # 2. FEATURE CONCATENATION BAR (y: 280 -> 330)
    # =========================================================================
    draw_rect(ax, 100, 280, 1700, 50, bg=C_WHITE, border=C_LINE, lw=1.4, r=6, z=3)
    ax.text(950, 305, r"Concatenated Dense Vector $\mathbf{x}_0 = [\mathbf{u}_{\mathrm{ALS}} \parallel \mathbf{v}_{\mathrm{ALS}} \parallel \mathbf{u}_{\mathrm{BPR}} \parallel \mathbf{v}_{\mathrm{BPR}} \parallel \mathbf{u}_{\mathrm{txt}} \parallel \mathbf{v}_{\mathrm{txt}} \parallel \mathbf{c}_{\mathrm{ctx}}] \in \mathbb{R}^{1669}$",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A", zorder=4)

    # Bifurcation arrows from concat into Two Parallel Streams
    draw_arrow(ax, (525, 330), (525, 385), color=C_CROSS_BORDER, lw=1.8)
    ax.text(545, 357, r"$\mathbf{x}_0$ feed", fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)

    draw_arrow(ax, (1375, 330), (1375, 385), color=C_DEEP_BORDER, lw=1.8)
    ax.text(1395, 357, r"$\mathbf{x}_0$ feed", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK)

    # =========================================================================
    # 3. DUAL-STREAM PARALLEL CORE (y: 385 -> 960)
    # =========================================================================

    # ----------------- STREAM A: DCN-V2 Feature Cross Network (Left) -----------------
    draw_rect(ax, 50, 385, 880, 575, bg=C_CROSS_FILL, border=C_CROSS_BORDER, lw=1.2, r=10, z=1)
    ax.text(75, 935, "STREAM A: Explicit Feature Cross Network (DCN-V2)", fontsize=12, fontweight="bold", color=C_CROSS_DARK)
    ax.text(910, 935, "Matrix-Degree Crosses", ha="right", fontsize=9.5, color=C_CROSS_DARK)

    # 3 Explicit Cross Stages
    cross_stages = [
        ("Cross Layer 1 (Order-2)", r"$\mathbf{x}_1 = \mathbf{x}_0 \odot (\mathbf{W}_0 \mathbf{x}_0) + \mathbf{x}_0$", 415),
        ("Cross Layer 2 (Order-3)", r"$\mathbf{x}_2 = \mathbf{x}_0 \odot (\mathbf{W}_1 \mathbf{x}_1) + \mathbf{x}_1$", 565),
        ("Cross Layer 3 (Order-4)", r"$\mathbf{x}_3 = \mathbf{x}_0 \odot (\mathbf{W}_2 \mathbf{x}_2) + \mathbf{x}_2$", 715),
    ]

    for stage_idx, (stitle, sformula, sy) in enumerate(cross_stages):
        draw_rect(ax, 80, sy, 820, 125, bg=C_WHITE, border=C_CROSS_BORDER, lw=1.0, r=6, z=2)
        ax.text(100, sy + 104, stitle, fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)
        ax.text(880, sy + 104, r"$\mathbf{W}_l \in \mathbb{R}^{D \times D}$", ha="right", fontsize=8.8, color="#64748B")

        # Visual DCN circuit inside stage:
        # [Input x_l] -> [Matrix W_l grid] -> [Node ⊙ with x_0] -> [Node ⊕ with x_l] -> [Output x_{l+1}]
        # 1. Input representation
        draw_rect(ax, 110, sy + 30, 90, 40, bg="#F1F5F9", border=C_LINE, lw=0.8, r=4)
        ax.text(155, sy + 50, f"$\\mathbf{{x}}_{stage_idx}$", ha="center", va="center", fontsize=10.5, fontweight="bold")

        # Arrow from input to Weight Matrix
        draw_arrow(ax, (200, sy + 50), (240, sy + 50), color=C_CROSS_DARK, lw=1.1)

        # 2. Visual Matrix Grid W_l
        draw_rect(ax, 240, sy + 25, 75, 50, bg=C_WHITE, border=C_CROSS_BORDER, lw=1.0, r=3)
        # Grid lines inside matrix
        for gi in range(1, 4):
            ax.plot([240 + gi*18.7, 240 + gi*18.7], [sy + 25, sy + 75], color=C_CROSS_BORDER, lw=0.5, alpha=0.7)
            ax.plot([240, 315], [sy + 25 + gi*12.5, sy + 25 + gi*12.5], color=C_CROSS_BORDER, lw=0.5, alpha=0.7)
        ax.text(277, sy + 50, r"$\mathbf{W}_l$", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_CROSS_DARK)

        # Arrow from W_l to Hadamard product ⊙
        draw_arrow(ax, (315, sy + 50), (370, sy + 50), color=C_CROSS_DARK, lw=1.1)

        # 3. Hadamard operator ⊙
        draw_op(ax, 385, sy + 50, r"$\odot$", radius=15, bg=C_CROSS_FILL, border=C_CROSS_BORDER, fg=C_CROSS_DARK, fs=13)

        # x0 input line descending into ⊙
        ax.text(385, sy + 15, r"$\mathbf{x}_0$ feed", ha="center", fontsize=7.8, color=C_CROSS_DARK)
        draw_arrow(ax, (385, sy + 23), (385, sy + 35), color=C_CROSS_DARK, lw=1.0)

        # Arrow from ⊙ to Addition ⊕
        draw_arrow(ax, (400, sy + 50), (460, sy + 50), color=C_CROSS_DARK, lw=1.1)

        # 4. Residual Addition operator ⊕
        draw_op(ax, 475, sy + 50, "+", radius=15, bg="#FEF3C7", border="#D97706", fg="#92400E", fs=14)

        # Skip Connection Loop: x_l around W_l to ⊕
        draw_ortho(ax, [(155, sy + 70), (155, sy + 88), (475, sy + 88), (475, sy + 65)], color=C_CROSS_DARK, lw=1.0)
        ax.text(315, sy + 74, "Identity skip loop", ha="center", va="center", fontsize=7.2, color=C_CROSS_DARK)

        # Arrow from ⊕ to Output x_{l+1}
        draw_arrow(ax, (490, sy + 50), (545, sy + 50), color=C_CROSS_DARK, lw=1.1)

        # 5. Output representation x_{l+1}
        draw_rect(ax, 545, sy + 30, 90, 40, bg="#F1F5F9", border=C_LINE, lw=0.8, r=4)
        ax.text(590, sy + 50, f"$\\mathbf{{x}}_{stage_idx+1}$", ha="center", va="center", fontsize=10.5, fontweight="bold")

        # Mathematical equation label on the right
        draw_rect(ax, 655, sy + 25, 230, 50, bg="#FBF7FF", border=C_CROSS_BORDER, lw=0.8, r=4)
        ax.text(770, sy + 50, sformula, ha="center", va="center", fontsize=9.2, color=C_CROSS_DARK)

        # Inter-stage vertical arrows
        if stage_idx < 2:
            draw_arrow(ax, (590, sy + 70), (590, sy + 150), color=C_CROSS_BORDER, lw=1.6)

    # Global Mean Pooling Readout
    draw_rect(ax, 80, 865, 820, 50, bg=C_WHITE, border=C_CROSS_BORDER, lw=1.2, r=6)
    ax.text(490, 890, r"Global Mean Pooling Readout:  $\bar{x}_{\mathrm{cross}} = \frac{1}{D} \sum_{k=1}^{1669} x_{3,k} \in \mathbb{R}^1$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_CROSS_DARK)
    draw_arrow(ax, (590, 840), (590, 865), color=C_CROSS_BORDER, lw=1.4)

    # ----------------- STREAM B: Deep Non-Linear MLP Network (Right) -----------------
    draw_rect(ax, 970, 385, 880, 575, bg=C_DEEP_FILL, border=C_DEEP_BORDER, lw=1.2, r=10, z=1)
    ax.text(995, 935, "STREAM B: Deep MLP Network", fontsize=11.5, fontweight="bold", color=C_DEEP_DARK)
    ax.text(1830, 935, "4 Dense Layers (ReLU, Dropout)", ha="right", fontsize=9.5, color=C_DEEP_DARK)

    # Visual Neural Network Layers with ACTUAL NEURON CIRCLES and SYNAPSES!
    mlp_tiers = [
        ("Dense Layer 1 (1669 → 512, ReLU, Drop 0.2)", 512, 7, 435),
        ("Dense Layer 2 (512 → 256, ReLU, Drop 0.1)", 256, 5, 585),
        ("Dense Layer 3 (256 → 128, ReLU)", 128, 4, 735),
    ]

    tier_centers = []
    for tier_idx, (t_label, t_units, n_circles, ty) in enumerate(mlp_tiers):
        draw_rect(ax, 1000, ty - 20, 820, 110, bg=C_WHITE, border=C_DEEP_BORDER, lw=1.0, r=6, z=2)
        ax.text(1020, ty + 70, t_label, fontsize=10, fontweight="bold", color=C_DEEP_DARK)

        # Draw circle neurons
        cx_start = 1100
        cx_spacing = 65
        current_layer_coords = []
        for ci in range(n_circles):
            cx = cx_start + ci * cx_spacing
            c_node = Circle((cx, ty + 20), 14, facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.0, zorder=4)
            ax.add_patch(c_node)
            current_layer_coords.append((cx, ty + 20))

        # Add "..." in the middle
        ax.text(cx_start + (n_circles-1)*cx_spacing + 40, ty + 20, "...", fontsize=14, fontweight="bold", color="#2563EB", va="center")
        c_last = Circle((cx_start + (n_circles-1)*cx_spacing + 80, ty + 20), 14, facecolor="#DBEAFE", edgecolor="#2563EB", lw=1.0, zorder=4)
        ax.add_patch(c_last)
        current_layer_coords.append((cx_start + (n_circles-1)*cx_spacing + 80, ty + 20))

        tier_centers.append(current_layer_coords)

        # Right side activation badge
        badge_text = r"$\mathbf{h}_" + str(tier_idx+1) + r" \in \mathbb{R}^{" + str(t_units) + r"}$"
        draw_rect(ax, 1640, ty - 5, 160, 50, bg="#F0F7FF", border=C_DEEP_BORDER, lw=0.8, r=4)
        ax.text(1720, ty + 20, badge_text, ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK)

    # Draw Synaptic Connection Lines between MLP layers!
    for l_idx in range(len(tier_centers) - 1):
        c1_list = tier_centers[l_idx]
        c2_list = tier_centers[l_idx+1]
        for p1 in c1_list:
            for p2 in c2_list:
                ax.plot([p1[0], p2[0]], [p1[1] + 14, p2[1] - 14], color="#93C5FD", lw=0.6, alpha=0.4, zorder=3)

    # Readout B: Linear Layer
    draw_rect(ax, 1000, 865, 820, 50, bg=C_WHITE, border=C_DEEP_BORDER, lw=1.2, r=6)
    # Single output neuron
    c_out_neuron = Circle((1040, 890), 14, facecolor="#FEF3C7", edgecolor="#D97706", lw=1.2, zorder=4)
    ax.add_patch(c_out_neuron)
    ax.text(1040, 890, "s", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#92400E", zorder=5)
    ax.text(1075, 890, r"Linear Scoring Readout:  $s_{\mathrm{deep}} = \mathbf{w}_4^T \mathbf{h}_3 + b_4 \in \mathbb{R}^1$",
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=C_DEEP_DARK)
    draw_arrow(ax, (1040, 825), (1040, 865), color=C_DEEP_BORDER, lw=1.4)

    # =========================================================================
    # 4. TOP: COMBINATION, LOSS & RANKING (y: 1010 -> 1260)
    # =========================================================================
    # Addition Circle at center (950, 1030)
    draw_op(ax, 950, 1030, "+", radius=22, bg=C_OP_FILL, border=C_OP_BORDER, fg=C_OP_TEXT, fs=18)

    # Route from Stream A (Cross Readout) to Addition
    draw_ortho(ax, [(490, 915), (490, 1030), (928, 1030)], color=C_CROSS_BORDER, lw=1.8)
    ax.text(700, 1045, r"$\bar{x}_{\mathrm{cross}}$ (explicit cross signal)", fontsize=10, fontweight="bold", color=C_CROSS_DARK, ha="center")

    # Route from Stream B (Deep Readout) to Addition
    draw_ortho(ax, [(1410, 915), (1410, 1030), (972, 1030)], color=C_DEEP_BORDER, lw=1.8)
    ax.text(1200, 1045, r"$s_{\mathrm{deep}}$ (deep representation score)", fontsize=10, fontweight="bold", color=C_DEEP_DARK, ha="center")

    # Final Combined Score Badge directly above Addition operator
    draw_rect(ax, 780, 1090, 340, 55, bg="#FFFBEB", border="#F59E0B", lw=1.4, r=6)
    ax.text(950, 1117, r"$\hat{s}(u, i) = s_{\mathrm{deep}} + \bar{x}_{\mathrm{cross}}$",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#92400E")
    draw_arrow(ax, (950, 1052), (950, 1090), color="#D97706", lw=1.8)

    # 4A. Left: Training Loss (Listwise Sampled Softmax with Distribution Bars!)
    draw_rect(ax, 50, 1070, 700, 185, bg="#FEF2F2", border="#F87171", lw=1.2, r=8, z=2)
    ax.text(70, 1232, "Training Objective: Listwise Softmax", fontsize=11, fontweight="bold", color="#991B1B")
    ax.text(730, 1232, r"$\tau = 0.20$", ha="right", fontsize=10, fontweight="bold", color="#991B1B")

    draw_rect(ax, 70, 1085, 660, 135, bg=C_WHITE, border="#FCA5A5", lw=0.8, r=4)
    ax.text(400, 1185, r"$\mathcal{L}_{\mathrm{listwise}} = -\log \frac{\exp(\hat{s}(u, i^+) / \tau)}{\exp(\hat{s}(u, i^+) / \tau) + \sum_{k=1}^{40} \exp(\hat{s}(u, i^-_k) / \tau)}$",
            ha="center", fontsize=11, fontweight="bold", color="#991B1B")

    # Visual probability distribution mini-bars
    draw_rect(ax, 160, 1105, 55, 35, bg="#DC2626", border="#991B1B", lw=0.8, r=2)
    ax.text(187, 1122, "Pos", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_WHITE)

    for ni in range(6):
        nh = max(8, 28 - ni*4)
        draw_rect(ax, 230 + ni*42, 1105, 32, nh, bg="#CBD5E1", border="#94A3B8", lw=0.6, r=2)
        ax.text(246 + ni*42, 1092, f"$-_{ni+1}$", ha="center", va="center", fontsize=7.5, color="#64748B")

    ax.text(500, 1122, "1 Positive + 40 Negatives\n(Direct rank optimization)", ha="left", va="center", fontsize=8.5, color="#7F1D1D")

    draw_ortho(ax, [(780, 1117), (750, 1117)], color="#991B1B", lw=1.6)

    # 4B. Right: Inference & Top-K Recommendation Serving (with Visual Ranked Bars!)
    draw_rect(ax, 1150, 1070, 700, 185, bg="#F0FDF4", border="#4ADE80", lw=1.2, r=8, z=2)
    ax.text(1170, 1232, "Inference: Top-K Ranking", fontsize=11, fontweight="bold", color="#166534")
    ax.text(1830, 1232, "Eval Protocol (1+99)", ha="right", fontsize=9.5, fontweight="bold", color="#166534")

    draw_rect(ax, 1170, 1085, 660, 135, bg=C_WHITE, border="#86EFAC", lw=0.8, r=4)
    ax.text(1500, 1190, r"$\hat{\mathbf{Y}} = \mathrm{argsort}_{i \in \mathcal{U}_{100}}(\hat{s}(u, i))[:10]$  $\rightarrow$  Recall@10 = 0.9004",
            ha="center", fontsize=10.5, fontweight="bold", color="#166534")

    # Visual ranked item bars (1 to 5)
    for ri in range(5):
        rw = 90 - ri*12
        rx = 1200 + ri*70
        draw_rect(ax, rx, 1115, 60, rw*0.35, bg="#FDE68A", border="#D97706", lw=0.7, r=3)
        ax.text(rx + 30, 1115 + rw*0.175, f"#{ri+1}", ha="center", va="center", fontsize=8, fontweight="bold", color="#92400E")

    ax.text(1680, 1130, "NDCG@10 = 0.7305\nMRR = 0.6819 (p < 1e-300)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#15803D")

    draw_ortho(ax, [(1120, 1117), (1150, 1117)], color="#166534", lw=1.6)

    # QA Text Collision Check
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    txts = [t for t in ax.texts if t.get_text().strip()]
    overlaps = []
    for i in range(len(txts)):
        for j in range(i+1, len(txts)):
            t1, t2 = txts[i], txts[j]
            b1 = t1.get_window_extent(ren)
            b2 = t2.get_window_extent(ren)
            if not (b1.x1 + 3 < b2.x0 or b1.x0 - 3 > b2.x1 or b1.y1 + 3 < b2.y0 or b1.y0 - 3 > b2.y1):
                overlaps.append((repr(t1.get_text()[:25]), repr(t2.get_text()[:25])))

    print(f"Total Text Elements: {len(txts)}")
    print(f"Collision Count: {len(overlaps)}")
    if overlaps:
        for o1, o2 in overlaps:
            print(f"  COLLISION: {o1} <---> {o2}")

    out_png = OUT_DIR / "fig_architecture_visual_network.png"
    out_svg = OUT_DIR / "fig_architecture_visual_network.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Visual Network Diagram generated:\n  PNG: {out_png}\n  SVG: {out_svg}")
    return len(overlaps)

if __name__ == "__main__":
    build_visual_diagram()
