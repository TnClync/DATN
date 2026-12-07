#!/usr/bin/env python3
"""
Bespoke Publication-Quality Architecture Diagram for Deep Hybrid Recommender (Early Fusion V3).
Original design tailored specifically for E-Commerce Recommendation:
- Dual-Tower Multi-Modal Input Space (User Sphere & Item Candidate Sphere)
- 1,669-dimensional Feature Concatenation & L2-Normalization Bar
- Symmetrical Dual-Stream Engine:
    * Left Stream: Explicit High-Order DCN-V2 Feature Cross Network (Vertical Stacking with recursive loops)
    * Right Stream: Pyramid Deep MLP Non-Linear Representation Network (Tapering Dense Blocks)
- Central Residual Highway & Aggregation
- Listwise Sampled Softmax Optimization & Top-K Cascading Output Cards
- 3D Isometric Tensor Blocks, Scientific Palette, Crisp Math Formulas
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- Scientific Color Palette -----------------
C_WHITE = "#FFFFFF"
C_BG = "#FFFFFF"
C_PANEL_BG = "#F8FAFC"
C_PANEL_BORDER = "#CBD5E1"
C_SLATE_DARK = "#0F172A"
C_SLATE_MID = "#475569"
C_SLATE_LIGHT = "#F1F5F9"
C_SLATE_BORDER = "#94A3B8"

# Themes
# User/CF (Blue)
C_USER_BG = "#EFF6FF"
C_USER_BORDER = "#60A5FA"
C_USER_DARK = "#1E40AF"

# Item/Content (Teal)
C_ITEM_BG = "#ECFDF5"
C_ITEM_BORDER = "#34D399"
C_ITEM_DARK = "#065F46"

# Context/Interaction (Amber)
C_CTX_BG = "#FFFBEB"
C_CTX_BORDER = "#FBBF24"
C_CTX_DARK = "#92400E"

# Stream A: Cross Network (Purple / Violet)
C_CROSS_BG = "#F5F3FF"
C_CROSS_BORDER = "#A78BFA"
C_CROSS_MID = "#7C3AED"
C_CROSS_DARK = "#4C1D95"

# Stream B: Deep MLP (Indigo / Royal Blue)
C_DEEP_BG = "#EEF2FF"
C_DEEP_BORDER = "#818CF8"
C_DEEP_MID = "#4F46E5"
C_DEEP_DARK = "#312E81"

# Loss / Objective (Rose / Crimson)
C_LOSS_BG = "#FEF2F2"
C_LOSS_BORDER = "#F87171"
C_LOSS_DARK = "#991B1B"

# Output Top-K (Emerald / Gold)
C_OUT_BG = "#F0FDF4"
C_OUT_BORDER = "#4ADE80"
C_OUT_DARK = "#166534"

# 3D Tensor Face Colors
T_CF_F, T_CF_T, T_CF_R = "#60A5FA", "#93C5FD", "#2563EB"
T_BPR_F, T_BPR_T, T_BPR_R = "#818CF8", "#A5B4FC", "#4F46E5"
T_TXT_F, T_TXT_T, T_TXT_R = "#34D399", "#6EE7B7", "#059669"
T_CTX_F, T_CTX_T, T_CTX_R = "#FBBF24", "#FDE68A", "#D97706"
T_GOLD_F, T_GOLD_T, T_GOLD_R = "#FBBF24", "#FDE68A", "#B45309"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "text.color": C_SLATE_DARK,
    "savefig.dpi": 300,
})

def draw_container(ax, x, y, w, h, title=None, badge=None, bg=C_PANEL_BG, border=C_PANEL_BORDER, lw=1.2, r=8, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=bg, edgecolor=border, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if title:
        ax.text(x + 14, y + h - 18, title, fontsize=11, fontweight="bold", color=C_SLATE_DARK, zorder=z+1)
    if badge:
        bx = x + w - 14
        p_b = FancyBboxPatch((bx - 90, y + h - 26), 90, 18, boxstyle="round,pad=0,rounding_size=4",
                             facecolor="#E2E8F0", edgecolor="none", zorder=z+1)
        ax.add_patch(p_b)
        ax.text(bx - 45, y + h - 17, badge, ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_SLATE_MID, zorder=z+2)
    return p

def draw_tensor_3d(ax, x, y, w, h, d, fc_f, fc_t, fc_r, ec="#FFFFFF", nx=5, ny=3, nz=2, z=4):
    sx = d * 0.60
    sy = d * 0.40
    # Top
    p_t = Polygon([(x, y+h), (x+w, y+h), (x+w+sx, y+h+sy), (x+sx, y+h+sy)], facecolor=fc_t, edgecolor=ec, lw=0.6, zorder=z)
    # Right
    p_r = Polygon([(x+w, y), (x+w+sx, y+sy), (x+w+sx, y+h+sy), (x+w, y+h)], facecolor=fc_r, edgecolor=ec, lw=0.6, zorder=z)
    # Front
    p_f = Polygon([(x, y), (x+w, y), (x+w, y+h), (x, y+h)], facecolor=fc_f, edgecolor=ec, lw=0.6, zorder=z+1)
    ax.add_patch(p_t); ax.add_patch(p_r); ax.add_patch(p_f)

    # Grid
    for i in range(1, nx):
        gx = x + i * (w / nx)
        ax.plot([gx, gx], [y, y+h], color=ec, lw=0.45, zorder=z+2)
        ax.plot([gx, gx+sx], [y+h, y+h+sy], color=ec, lw=0.45, zorder=z+2)
    for j in range(1, ny):
        gy = y + j * (h / ny)
        ax.plot([x, x+w], [gy, gy], color=ec, lw=0.45, zorder=z+2)
        ax.plot([x+w, x+w+sx], [gy, gy+sy], color=ec, lw=0.45, zorder=z+2)

def draw_arrow(ax, p1, p2, color=C_SLATE_MID, lw=1.2, ms=11, z=6):
    ax.annotate("", xy=p2, xycoords="data", xytext=p1, textcoords="data",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0,
                                capstyle="round", joinstyle="round"), zorder=z)

def draw_ortho(ax, pts, color=C_SLATE_MID, lw=1.2, ms=11, z=6):
    for i in range(len(pts)-2):
        ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], color=color, lw=lw, zorder=z)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)

def build_bespoke_diagram():
    fig, ax = plt.subplots(figsize=(20, 13))
    ax.set_xlim(0, 2000)
    ax.set_ylim(0, 1300)
    ax.axis("off")

    # =========================================================================
    # HEADER: Scientific Paper Title & Attribution
    # =========================================================================
    ax.text(1000, 1265, "Deep Hybrid Recommendation Architecture (Early Fusion V3)",
            ha="center", va="center", fontsize=18, fontweight="bold", color="#0F172A")
    ax.text(1000, 1238, r"Explicit High-Order Feature Interactions $\otimes$ Deep Non-Linear Representations with Listwise Softmax Optimization",
            ha="center", va="center", fontsize=11, color="#475569")

    # =========================================================================
    # TIER 1 (BOTTOM): Multi-Modal Representation Spaces & Retrieval Bridge
    # =========================================================================
    # 1A. User Representation Space (Bottom Left)
    draw_container(ax, 30, 40, 580, 310, "A. USER MULTI-MODAL PROFILE SPACE", "User u", C_USER_BG, C_USER_BORDER)

    # Subcard 1: User CF factors
    p_u1 = FancyBboxPatch((48, 195), 260, 120, boxstyle="round,pad=0,rounding_size=6",
                          facecolor=C_WHITE, edgecolor=C_USER_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_u1)
    ax.text(60, 298, "User Behavioral Factors (ALS & BPR)", fontsize=9, fontweight="bold", color=C_USER_DARK)
    ax.text(60, 280, r"$\mathbf{u}_{\mathrm{ALS}} \in \mathbb{R}^{32} \;\parallel\; \mathbf{u}_{\mathrm{BPR}} \in \mathbb{R}^{32}$", fontsize=9, color=C_SLATE_DARK)
    draw_tensor_3d(ax, 75, 210, 85, 45, 25, T_CF_F, T_CF_T, T_CF_R, nx=4, ny=2, nz=2)
    draw_tensor_3d(ax, 185, 210, 85, 45, 25, T_BPR_F, T_BPR_T, T_BPR_R, nx=4, ny=2, nz=2)
    ax.text(117, 198, "ALS: 32-d", ha="center", fontsize=7.5, color=C_SLATE_MID)
    ax.text(227, 198, "BPR: 32-d", ha="center", fontsize=7.5, color=C_SLATE_MID)

    # Subcard 2: SBERT Mean Profile
    p_u2 = FancyBboxPatch((322, 195), 272, 120, boxstyle="round,pad=0,rounding_size=6",
                          facecolor=C_WHITE, edgecolor=C_ITEM_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_u2)
    ax.text(334, 298, "Semantic History Profile (SBERT)", fontsize=9, fontweight="bold", color=C_ITEM_DARK)
    ax.text(334, 280, r"$\mathbf{u}_{\mathrm{txt}} = \frac{1}{|\mathcal{H}_u|}\sum_{i \in \mathcal{H}_u} \mathbf{v}_{\mathrm{txt}}^{(i)} \in \mathbb{R}^{768}$",
            fontsize=8.5, color=C_SLATE_DARK)
    draw_tensor_3d(ax, 385, 210, 150, 45, 26, T_TXT_F, T_TXT_T, T_TXT_R, nx=8, ny=2, nz=2)
    ax.text(460, 198, "768-d (Leak-free, metadata-only)", ha="center", fontsize=7.5, color=C_SLATE_MID)

    # Bottom notes for User Space
    p_unote = FancyBboxPatch((48, 55), 546, 125, boxstyle="round,pad=0,rounding_size=6",
                             facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8, zorder=3)
    ax.add_patch(p_unote)
    ax.text(60, 158, "User Interaction History & Candidate Retrieval Filter", fontsize=8.8, fontweight="bold", color="#15803D")
    ax.text(60, 138, r"• Train history sequence $\mathcal{H}_u = (i_1, i_2, \dots, i_t)$, $t = |\mathcal{H}_u| \geq 3$ interactions", fontsize=8.2, color=C_SLATE_DARK)
    ax.text(60, 118, "• Active User Base: 2,559,404 users across Amazon categories (15.7M ratings)", fontsize=8.2, color=C_SLATE_MID)
    ax.text(60, 98, "• Leak-Free Constraint: Profiles strictly built on train splits; val/test strictly held out", fontsize=8.2, color="#047857")
    ax.text(60, 78, r"• User Representation Dimension: $32 + 32 + 768 = \mathbf{832\text{ dimensions}}$", fontsize=8.5, fontweight="bold", color=C_USER_DARK)

    # 1B. Item Candidate Space (Bottom Right)
    draw_container(ax, 1390, 40, 580, 310, "B. ITEM CANDIDATE MULTI-MODAL SPACE", "Candidate i", C_ITEM_BG, C_ITEM_BORDER)

    p_i1 = FancyBboxPatch((1408, 195), 260, 120, boxstyle="round,pad=0,rounding_size=6",
                          facecolor=C_WHITE, edgecolor=C_USER_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_i1)
    ax.text(1420, 298, "Candidate Behavioral Factors (ALS & BPR)", fontsize=9, fontweight="bold", color=C_USER_DARK)
    ax.text(1420, 280, r"$\mathbf{v}_{\mathrm{ALS}} \in \mathbb{R}^{32} \;\parallel\; \mathbf{v}_{\mathrm{BPR}} \in \mathbb{R}^{32}$", fontsize=9, color=C_SLATE_DARK)
    draw_tensor_3d(ax, 1435, 210, 85, 45, 25, T_CF_F, T_CF_T, T_CF_R, nx=4, ny=2, nz=2)
    draw_tensor_3d(ax, 1545, 210, 85, 45, 25, T_BPR_F, T_BPR_T, T_BPR_R, nx=4, ny=2, nz=2)
    ax.text(1477, 198, "ALS: 32-d", ha="center", fontsize=7.5, color=C_SLATE_MID)
    ax.text(1587, 198, "BPR: 32-d", ha="center", fontsize=7.5, color=C_SLATE_MID)

    p_i2 = FancyBboxPatch((1682, 195), 272, 120, boxstyle="round,pad=0,rounding_size=6",
                          facecolor=C_WHITE, edgecolor=C_ITEM_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_i2)
    ax.text(1694, 298, "Metadata SBERT v2 Representation", fontsize=9, fontweight="bold", color=C_ITEM_DARK)
    ax.text(1694, 280, r"$\mathbf{v}_{\mathrm{txt}} = \mathrm{SBERT}(\text{Title, Brand, Cat}) \in \mathbb{R}^{768}$",
            fontsize=8.5, color=C_SLATE_DARK)
    draw_tensor_3d(ax, 1745, 210, 150, 45, 26, T_TXT_F, T_TXT_T, T_TXT_R, nx=8, ny=2, nz=2)
    ax.text(1820, 198, "768-d (99.97% catalog coverage)", ha="center", fontsize=7.5, color=C_SLATE_MID)

    p_inote = FancyBboxPatch((1408, 55), 546, 125, boxstyle="round,pad=0,rounding_size=6",
                             facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8, zorder=3)
    ax.add_patch(p_inote)
    ax.text(1420, 158, "Stage 1 Multi-Branch Retrieval & Union Pool", fontsize=8.8, fontweight="bold", color="#1E40AF")
    ax.text(1420, 138, r"• Candidate Pool: $\mathcal{U} = \mathrm{Top60(ALS)} \cup \mathrm{Top60(GCN)} \cup \mathrm{Top60(SBERT)} \cup \mathrm{Top15(Pop)}$", fontsize=8.2, color=C_SLATE_DARK)
    ax.text(1420, 118, "• Total Item Catalog: 2,464,371 items (Metadata rebuild v4: 3.69M records)", fontsize=8.2, color=C_SLATE_MID)
    ax.text(1420, 98, r"• Deduplicated candidate set size: $|\mathcal{U}| \approx 140 - 220$ items per user query", fontsize=8.2, color="#1D4ED8")
    ax.text(1420, 78, r"• Item Representation Dimension: $32 + 32 + 768 = \mathbf{832\text{ dimensions}}$", fontsize=8.5, fontweight="bold", color=C_ITEM_DARK)

    # 1C. Interaction & Statistics Bridge (Center Bottom)
    draw_container(ax, 640, 40, 720, 310, "C. DYNAMIC INTERACTION & CONTEXT ENGINE", "Context z", C_CTX_BG, C_CTX_BORDER)

    # 3 sub-features in Center
    draw_tensor_3d(ax, 920, 205, 160, 50, 28, T_CTX_F, T_CTX_T, T_CTX_R, nx=6, ny=2, nz=2)
    ax.text(1000, 190, r"$\mathbf{C}_{\mathrm{ctx}} = [z_{\mathrm{cf}}, z_{\mathrm{bpr}}, z_{\mathrm{txt}}, \log(1+\mathrm{pop}), \log(1+\mathrm{hist})]^T \in \mathbb{R}^5$",
            ha="center", fontsize=9.2, fontweight="bold", color=C_CTX_DARK)

    # Formulas & explanation inside Center
    p_cbox = FancyBboxPatch((660, 55), 680, 115, boxstyle="round,pad=0,rounding_size=6",
                            facecolor=C_WHITE, edgecolor=C_CTX_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_cbox)
    ax.text(1000, 148, r"Per-User Score Normalization:  $z_k(u, i) = \frac{s_k(u, i) - \mu_u}{\sigma_u + \epsilon}$",
            ha="center", fontsize=9.8, fontweight="bold", color="#B45309")
    ax.text(1000, 126, "Harmonizes raw score distributions across diverse branches before non-linear crossing",
            ha="center", fontsize=8.2, color=C_SLATE_MID)
    ax.text(1000, 102, "Popularity & Activity priors: log1p(item_interaction_count) and log1p(user_history_length)",
            ha="center", fontsize=8.2, color=C_SLATE_DARK)
    ax.text(1000, 78, r"Total Dimensionality:  $832 \text{ (User)} + 832 \text{ (Item)} + 5 \text{ (Context)} = \mathbf{1,669\text{ Dimensions}}$",
            ha="center", fontsize=9.5, fontweight="bold", color="#78350F")

    # =========================================================================
    # TIER 2 (MID-LOWER): Unified Feature Concatenation Bar & L2 Normalization
    # =========================================================================
    p_concat = FancyBboxPatch((150, 390), 1700, 60, boxstyle="round,pad=0,rounding_size=8",
                              facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.5, zorder=3)
    ax.add_patch(p_concat)

    # Segmented colored indicators along the concat bar
    p_s1 = FancyBboxPatch((170, 400), 280, 40, boxstyle="round,pad=0,rounding_size=5", facecolor="#DBEAFE", edgecolor="#93C5FD", zorder=4)
    p_s2 = FancyBboxPatch((460, 400), 280, 40, boxstyle="round,pad=0,rounding_size=5", facecolor="#E0E7FF", edgecolor="#A5B4FC", zorder=4)
    p_s3 = FancyBboxPatch((750, 400), 500, 40, boxstyle="round,pad=0,rounding_size=5", facecolor="#D1FAE5", edgecolor="#6EE7B7", zorder=4)
    p_s4 = FancyBboxPatch((1260, 400), 500, 40, boxstyle="round,pad=0,rounding_size=5", facecolor="#FEF3C7", edgecolor="#FCD34D", zorder=4)
    p_s5 = FancyBboxPatch((1770, 400), 60, 40, boxstyle="round,pad=0,rounding_size=5", facecolor="#FCE7F3", edgecolor="#F472B6", zorder=4)
    ax.add_patch(p_s1); ax.add_patch(p_s2); ax.add_patch(p_s3); ax.add_patch(p_s4); ax.add_patch(p_s5)

    ax.text(310, 420, r"$\mathbf{u}_{\mathrm{CF}} \parallel \mathbf{v}_{\mathrm{CF}}$ (64-d)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E40AF", zorder=5)
    ax.text(600, 420, r"$\mathbf{u}_{\mathrm{BPR}} \parallel \mathbf{v}_{\mathrm{BPR}}$ (64-d)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#3730A3", zorder=5)
    ax.text(1000, 420, r"User & Item SBERT Text Embeddings $\mathbf{u}_{\mathrm{txt}} \parallel \mathbf{v}_{\mathrm{txt}}$ (1,536-d, L2-Normalized)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#065F46", zorder=5)
    ax.text(1510, 420, r"Per-User Z-Scores & Activity Statistics (5-d)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400E", zorder=5)
    ax.text(1800, 420, r"$\mathbf{x}_0$", ha="center", va="center", fontsize=10, fontweight="bold", color="#9D174D", zorder=5)

    # Arrows feeding from Tier 1 up to Concat Bar
    draw_arrow(ax, (320, 350), (320, 390), color=C_USER_DARK, lw=1.6)
    draw_arrow(ax, (1000, 350), (1000, 390), color=C_CTX_DARK, lw=1.6)
    draw_arrow(ax, (1680, 350), (1680, 390), color=C_ITEM_DARK, lw=1.6)

    # Output annotation of Concat Bar
    ax.text(1000, 465, r"$\mathbf{x}_0 = [\mathbf{u}_{\mathrm{ALS}} \parallel \mathbf{v}_{\mathrm{ALS}} \parallel \mathbf{u}_{\mathrm{BPR}} \parallel \mathbf{v}_{\mathrm{BPR}} \parallel \mathbf{u}_{\mathrm{txt}} \parallel \mathbf{v}_{\mathrm{txt}} \parallel \mathbf{z} \parallel \mathbf{ctx}] \in \mathbb{R}^{1669}$",
            ha="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    # =========================================================================
    # TIER 3 (CENTER-MAIN): SYMMETRICAL DUAL-STREAM ENGINE
    # =========================================================================
    # Branch A: Explicit High-Order Feature Cross Network (Left Engine)
    draw_container(ax, 80, 500, 840, 500, "STREAM A: EXPLICIT HIGH-ORDER FEATURE CROSS NETWORK (DCN-V2)", "Order 3 Interaction", C_CROSS_BG, C_CROSS_BORDER)

    # Cross Layer 1
    p_cl1 = FancyBboxPatch((110, 850), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_CROSS_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_cl1)
    ax.text(130, 925, "Cross Layer 1 (Degree-2 Feature Cross)", fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)
    ax.text(500, 898, r"$\mathbf{x}_1 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_0 \mathbf{x}_0) + \mathbf{x}_0$", fontsize=11, fontweight="bold", color="#6D28D9", ha="center")
    ax.text(870, 925, r"$\mathbf{W}_0 \in \mathbb{R}^{1669 \times 1669}$", ha="right", fontsize=8.5, color=C_SLATE_MID)
    ax.text(500, 868, "Binds pairwise combinations of CF latent factors and semantic text tokens", ha="center", fontsize=8, color=C_SLATE_MID)

    # Cross Layer 2
    p_cl2 = FancyBboxPatch((110, 715), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_CROSS_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_cl2)
    ax.text(130, 790, "Cross Layer 2 (Degree-3 Feature Cross)", fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)
    ax.text(500, 763, r"$\mathbf{x}_2 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_1 \mathbf{x}_1) + \mathbf{x}_1$", fontsize=11, fontweight="bold", color="#6D28D9", ha="center")
    ax.text(870, 790, r"$\mathbf{W}_1 \in \mathbb{R}^{1669 \times 1669}$", ha="right", fontsize=8.5, color=C_SLATE_MID)
    ax.text(500, 733, "Propagates triplet interactions: CF behavior × Category semantics × Popularity", ha="center", fontsize=8, color=C_SLATE_MID)

    # Cross Layer 3
    p_cl3 = FancyBboxPatch((110, 580), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_CROSS_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_cl3)
    ax.text(130, 655, "Cross Layer 3 (Degree-4 Feature Cross)", fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)
    ax.text(500, 628, r"$\mathbf{x}_3 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_2 \mathbf{x}_2) + \mathbf{x}_2$", fontsize=11, fontweight="bold", color="#6D28D9", ha="center")
    ax.text(870, 655, r"$\mathbf{W}_2 \in \mathbb{R}^{1669 \times 1669}$", ha="right", fontsize=8.5, color=C_SLATE_MID)
    ax.text(500, 598, "Captures high-order multi-modal resonance without combinatorial explosion", ha="center", fontsize=8, color=C_SLATE_MID)

    # Arrows between Cross layers
    draw_arrow(ax, (500, 850), (500, 810), color=C_CROSS_MID, lw=1.6)
    draw_arrow(ax, (500, 715), (500, 675), color=C_CROSS_MID, lw=1.6)

    # Input feed x0 branching to Cross Network
    draw_ortho(ax, [(500, 450), (500, 500), (500, 945)], color=C_CROSS_DARK, lw=1.8)
    ax.text(515, 475, r"$\mathbf{x}_0$ input", fontsize=9, fontweight="bold", color=C_CROSS_DARK)

    # Left Highway: Global Pooling readout
    p_cpool = FancyBboxPatch((110, 515), 780, 45, boxstyle="round,pad=0,rounding_size=6",
                             facecolor="#EDE9FE", edgecolor="#8B5CF6", lw=1.0, zorder=3)
    ax.add_patch(p_cpool)
    ax.text(500, 537, r"Global Mean Readout:  $\bar{x}_{\mathrm{cross}} = \frac{1}{D} \sum_{k=1}^{1669} x_{3,k} \in \mathbb{R}^1$",
            ha="center", fontsize=9.8, fontweight="bold", color=C_CROSS_DARK)
    draw_arrow(ax, (500, 580), (500, 560), color=C_CROSS_DARK, lw=1.5)

    # Branch B: Deep Non-Linear Feature Representation (Right Engine)
    draw_container(ax, 1080, 500, 840, 500, "STREAM B: PYRAMID DEEP NON-LINEAR REPRESENTATION (MLP)", "Implicit Dense Layers", C_DEEP_BG, C_DEEP_BORDER)

    # Dense 1: 1669 -> 512
    p_dl1 = FancyBboxPatch((1110, 850), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_DEEP_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_dl1)
    ax.text(1130, 925, "Dense Layer 1 (Dimension Compression)", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK)
    ax.text(1500, 898, r"$\mathbf{h}_1 = \mathrm{Dropout}_{0.2}\left(\mathrm{ReLU}(\mathbf{W}_1 \mathbf{x}_0 + \mathbf{b}_1)\right) \in \mathbb{R}^{512}$", fontsize=10.5, fontweight="bold", color="#3730A3", ha="center")
    ax.text(1870, 925, r"$1669 \to 512$", ha="right", fontsize=9, fontweight="bold", color=C_SLATE_MID)
    ax.text(1500, 868, "Substantial non-linear dimensional projection with aggressive 20% feature dropout", ha="center", fontsize=8, color=C_SLATE_MID)

    # Dense 2: 512 -> 256
    p_dl2 = FancyBboxPatch((1110, 715), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_DEEP_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_dl2)
    ax.text(1130, 790, "Dense Layer 2 (Abstract Concept Space)", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK)
    ax.text(1500, 763, r"$\mathbf{h}_2 = \mathrm{Dropout}_{0.1}\left(\mathrm{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)\right) \in \mathbb{R}^{256}$", fontsize=10.5, fontweight="bold", color="#3730A3", ha="center")
    ax.text(1870, 790, r"$512 \to 256$", ha="right", fontsize=9, fontweight="bold", color=C_SLATE_MID)
    ax.text(1500, 733, "Synthesizes implicit deep cross-modal correlations with 10% regularization", ha="center", fontsize=8, color=C_SLATE_MID)

    # Dense 3: 256 -> 128
    p_dl3 = FancyBboxPatch((1110, 580), 780, 95, boxstyle="round,pad=0,rounding_size=8", facecolor=C_WHITE, edgecolor=C_DEEP_BORDER, lw=1.1, zorder=3)
    ax.add_patch(p_dl3)
    ax.text(1130, 655, "Dense Layer 3 (Refinement Manifold)", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK)
    ax.text(1500, 628, r"$\mathbf{h}_3 = \mathrm{ReLU}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3) \in \mathbb{R}^{128}$", fontsize=10.5, fontweight="bold", color="#3730A3", ha="center")
    ax.text(1870, 655, r"$256 \to 128$", ha="right", fontsize=9, fontweight="bold", color=C_SLATE_MID)
    ax.text(1500, 598, "Non-linear manifold convergence without dropout for sharp decision boundary", ha="center", fontsize=8, color=C_SLATE_MID)

    # Arrows between Dense layers
    draw_arrow(ax, (1500, 850), (1500, 810), color=C_DEEP_MID, lw=1.6)
    draw_arrow(ax, (1500, 715), (1500, 675), color=C_DEEP_MID, lw=1.6)

    # Input feed x0 branching to Deep MLP
    draw_ortho(ax, [(1500, 450), (1500, 500), (1500, 945)], color=C_DEEP_DARK, lw=1.8)
    ax.text(1515, 475, r"$\mathbf{x}_0$ input", fontsize=9, fontweight="bold", color=C_DEEP_DARK)

    # Right Highway: Deep Scalar Readout
    p_dpool = FancyBboxPatch((1110, 515), 780, 45, boxstyle="round,pad=0,rounding_size=6",
                             facecolor="#E0E7FF", edgecolor="#6366F1", lw=1.0, zorder=3)
    ax.add_patch(p_dpool)
    ax.text(1500, 537, r"Linear Scoring Readout:  $s_{\mathrm{deep}} = \mathbf{w}_4^T \mathbf{h}_3 + b_4 \in \mathbb{R}^1$",
            ha="center", fontsize=9.8, fontweight="bold", color=C_DEEP_DARK)
    draw_arrow(ax, (1500, 580), (1500, 560), color=C_DEEP_DARK, lw=1.5)

    # =========================================================================
    # TIER 4 (TOP): RESIDUAL ADDITION, LISTWISE SOFTMAX & RANKED OUTPUT
    # =========================================================================
    # 4A. Center Residual Readout Node
    c_add = Circle((1000, 1070), 32, facecolor="#FEF3C7", edgecolor="#D97706", lw=2.0, zorder=6)
    ax.add_patch(c_add)
    ax.text(1000, 1070, "+", ha="center", va="center", fontsize=24, fontweight="bold", color="#92400E", zorder=7)

    ax.text(1000, 1025, r"Residual Combination: $\hat{s}(u, i) = s_{\mathrm{deep}} + \bar{x}_{\mathrm{cross}}$",
            ha="center", fontsize=10.5, fontweight="bold", color="#78350F")

    # Connect Streams to + Operator
    draw_ortho(ax, [(500, 515), (500, 1070), (968, 1070)], color=C_CROSS_DARK, lw=2.0)
    ax.text(540, 1085, r"$\bar{x}_{\mathrm{cross}}$ (explicit cross signal)", fontsize=9.5, fontweight="bold", color=C_CROSS_DARK)

    draw_ortho(ax, [(1500, 515), (1500, 1070), (1032, 1070)], color=C_DEEP_DARK, lw=2.0)
    ax.text(1460, 1085, r"$s_{\mathrm{deep}}$ (deep non-linear score)", fontsize=9.5, fontweight="bold", color=C_DEEP_DARK, ha="right")

    # 4B. Top-Left: Listwise Sampled Softmax Optimization
    draw_container(ax, 80, 1030, 400, 185, "OPTIMIZATION OBJECTIVE", "Sampled Softmax", C_LOSS_BG, C_LOSS_BORDER)
    p_lbox = FancyBboxPatch((95, 1045), 370, 135, boxstyle="round,pad=0,rounding_size=6",
                            facecolor=C_WHITE, edgecolor=C_LOSS_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_lbox)
    ax.text(280, 1152, r"$\mathcal{L}_{\mathrm{listwise}} = -\log \frac{\exp(\hat{s}(u, i^+) / \tau)}{\sum_{j \in \mathcal{C}_u} \exp(\hat{s}(u, j) / \tau)}$",
            ha="center", fontsize=10.5, fontweight="bold", color="#991B1B")
    ax.text(280, 1115, r"Candidate Set $\mathcal{C}_u = \{i^+\} \cup \{i^-_1, \dots, i^-_{40}\}$ (1 Pos + 40 Neg)",
            ha="center", fontsize=8.5, color=C_SLATE_DARK)
    ax.text(280, 1090, r"Temperature Scaling: $\tau = 0.20$  $\vert$  AdamW lr = 1e-3",
            ha="center", fontsize=8.2, color="#B91C1C", fontweight="bold")
    ax.text(280, 1065, "Directly optimizes relative ranking over pointwise probability",
            ha="center", fontsize=7.8, color=C_SLATE_MID)

    # Arrow from + to Loss
    draw_ortho(ax, [(968, 1090), (480, 1090)], color="#991B1B", lw=1.6)

    # 4C. Top-Right: Top-K Recommendation Serving & Evaluation
    draw_container(ax, 1520, 1030, 400, 185, "SERVING & EVALUATION (1+99)", "Recall@10 = 0.9004", C_OUT_BG, C_OUT_BORDER)
    p_rbox = FancyBboxPatch((1535, 1045), 370, 135, boxstyle="round,pad=0,rounding_size=6",
                            facecolor=C_WHITE, edgecolor=C_OUT_BORDER, lw=0.9, zorder=3)
    ax.add_patch(p_rbox)
    ax.text(1720, 1155, r"Top-K Personalized Recommendation List $\hat{\mathbf{Y}}$", ha="center", fontsize=9.2, fontweight="bold", color="#166534")

    # Cascading 3D ranked item bars
    draw_tensor_3d(ax, 1560, 1085, 120, 24, 15, T_GOLD_F, T_GOLD_T, T_GOLD_R, nx=4, ny=1, nz=1)
    ax.text(1705, 1100, "Ranked Items 1..10", fontsize=8.2, fontweight="bold", color="#92400E")

    # Empirical Results
    ax.text(1720, 1070, r"Recall@10: $\mathbf{0.9004}$ [0.8922; 0.9084]  (+22.5% vs. ALS)", ha="center", fontsize=8.5, fontweight="bold", color="#15803D")
    ax.text(1720, 1052, r"NDCG@10: $\mathbf{0.7305}$  $\vert$  MRR: $\mathbf{0.6819}$  $\vert$  Wilcoxon $p < 10^{-300}$", ha="center", fontsize=8.2, color="#166534")

    # Arrow from + to Output
    draw_ortho(ax, [(1032, 1090), (1520, 1090)], color="#15803D", lw=1.6)

    # =========================================================================
    # FOOTER: Academic Metadata & Parameters Ribbon
    # =========================================================================
    p_ribbon = FancyBboxPatch((100, 10), 1800, 22, boxstyle="round,pad=0,rounding_size=4",
                             facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, zorder=2)
    ax.add_patch(p_ribbon)
    ribbon_str = (
        r"$\mathbf{Catalog:}$ 2,464,371 items   $\vert$   "
        r"$\mathbf{Users:}$ 2,559,404   $\vert$   "
        r"$\mathbf{Input:}$ $\mathbf{x}_0 \in \mathbb{R}^{1669}$   $\vert$   "
        r"$\mathbf{Cross:}$ 3 Layers (Degree 4)   $\vert$   "
        r"$\mathbf{Deep:}$ 512-256-128-1   $\vert$   "
        r"$\mathbf{Softmax:}$ $\tau = 0.20$   $\vert$   "
        r"$\mathbf{Protocol:}$ 1 pos + 99 neg (N=5,000 paired users, seed fixed)"
    )
    ax.text(1000, 21, ribbon_str, ha="center", va="center", fontsize=8.2, color="#475569", zorder=3)

    fig.tight_layout()
    out_png = OUT_DIR / "fig_architecture_bespoke_recsys.png"
    out_svg = OUT_DIR / "fig_architecture_bespoke_recsys.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated Bespoke Architecture Diagram:\n  PNG: {out_png}\n  SVG: {out_svg}")

if __name__ == "__main__":
    build_bespoke_diagram()
