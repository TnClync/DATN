#!/usr/bin/env python3
"""
Authentic, Human-Grade Research Paper Architecture Diagram (Early Fusion V3).
Aesthetic principles of genuine ACM RecSys / IEEE TKDE / KDD papers:
- Clean, restrained, publication-standard palette (No AI rainbow/bloat)
- ZERO conversational/AI paragraphs inside boxes; only formal math & dimensions
- High data-to-ink ratio (Tufte style): crisp 1px strokes, clear routing, elegant LaTeX math
- True vector clarity (300 DPI PNG + vector SVG)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------- Authentic Academic Palette -----------------
# Restrained, professional journal palette (IEEE / ACM / Springer style)
C_WHITE = "#FFFFFF"
C_LINE = "#334155"         # Sharp slate border (1.0 pt)
C_LINE_MUTED = "#64748B"   # Secondary line
C_LINE_LIGHT = "#CBD5E1"   # Divider line

C_FILL_MAIN = "#F8FAFC"    # Crisp off-white / light slate
C_FILL_ACCENT = "#F1F5F9"  # Neutral light grey
C_FILL_BLUE = "#F0F7FF"    # Subtle ice blue for embeddings
C_FILL_PURPLE = "#FBF7FF"  # Subtle violet for cross net
C_FILL_ORANGE = "#FFFBF2"  # Subtle warm tint for readout

C_TEXT_MAIN = "#0F172A"    # Dark slate text
C_TEXT_MUTED = "#475569"   # Muted grey text
C_TEXT_MATH = "#1E293B"    # Math notation

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "figure.facecolor": C_WHITE,
    "axes.facecolor": C_WHITE,
    "text.color": C_TEXT_MAIN,
    "savefig.dpi": 300,
})

def draw_rect(ax, x, y, w, h, bg=C_WHITE, border=C_LINE, lw=1.0, r=4, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=bg, edgecolor=border, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p

def draw_op(ax, x, y, text, radius=16, bg=C_WHITE, border=C_LINE, fs=14, z=5):
    c = Circle((x, y), radius, facecolor=bg, edgecolor=border, linewidth=1.1, zorder=z)
    ax.add_patch(c)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=C_TEXT_MAIN, zorder=z+1)

def draw_arrow(ax, p1, p2, color=C_LINE, lw=1.1, ms=10, z=4):
    ax.annotate("", xy=p2, xycoords="data", xytext=p1, textcoords="data",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0,
                                capstyle="round", joinstyle="round"), zorder=z)

def draw_ortho(ax, pts, color=C_LINE, lw=1.1, ms=10, z=4):
    for i in range(len(pts)-2):
        ax.plot([pts[i][0], pts[i+1][0]], [pts[i][1], pts[i+1][1]], color=color, lw=lw, zorder=z)
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)

def build_paper_diagram():
    # Standard 16:10 landscape figure layout
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_xlim(0, 1600)
    ax.set_ylim(0, 1100)
    ax.axis("off")

    # =========================================================================
    # 1. BOTTOM: RAW INPUTS & EMBEDDING LAYER (y: 60 -> 240)
    # =========================================================================
    draw_rect(ax, 60, 60, 1480, 175, bg=C_FILL_MAIN, border=C_LINE_LIGHT, lw=1.0, r=6, z=1)
    ax.text(80, 215, "Feature Embedding & Representation Layer", fontsize=11, fontweight="bold", color=C_TEXT_MAIN)
    ax.text(1520, 215, r"$\mathbf{x}_0 \in \mathbb{R}^{1671}$", ha="right", fontsize=11, fontweight="bold", color=C_TEXT_MAIN)

    # 4 Input Embedding Blocks
    # [1] ALS CF
    draw_rect(ax, 80, 80, 310, 110, bg=C_FILL_BLUE, border=C_LINE, lw=1.0, r=4)
    ax.text(235, 165, "Collaborative Factors (ALS)", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(235, 138, r"$\mathbf{u}_{\mathrm{ALS}} \parallel \mathbf{v}_{\mathrm{ALS}} \in \mathbb{R}^{64}$", ha="center", fontsize=10, color=C_TEXT_MATH)
    ax.text(235, 105, r"$\mathbf{u}_{\mathrm{ALS}} \in \mathbb{R}^{32}, \;\mathbf{v}_{\mathrm{ALS}} \in \mathbb{R}^{32}$ (L2-norm)", ha="center", fontsize=8.5, color=C_TEXT_MUTED)

    # [2] BPR Pairwise
    draw_rect(ax, 420, 80, 310, 110, bg=C_FILL_BLUE, border=C_LINE, lw=1.0, r=4)
    ax.text(575, 165, "Pairwise Factors (BPR)", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(575, 138, r"$\mathbf{u}_{\mathrm{BPR}} \parallel \mathbf{v}_{\mathrm{BPR}} \in \mathbb{R}^{64}$", ha="center", fontsize=10, color=C_TEXT_MATH)
    ax.text(575, 105, r"$\mathbf{u}_{\mathrm{BPR}} \in \mathbb{R}^{32}, \;\mathbf{v}_{\mathrm{BPR}} \in \mathbb{R}^{32}$ (L2-norm)", ha="center", fontsize=8.5, color=C_TEXT_MUTED)

    # [3] SBERT Text
    draw_rect(ax, 760, 80, 460, 110, bg=C_FILL_BLUE, border=C_LINE, lw=1.0, r=4)
    ax.text(990, 165, "Semantic Text Embeddings (SBERT v2)", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(990, 138, r"$\mathbf{u}_{\mathrm{txt}} \parallel \mathbf{v}_{\mathrm{txt}} \in \mathbb{R}^{1536}$", ha="center", fontsize=10, color=C_TEXT_MATH)
    ax.text(990, 105, r"$\mathbf{u}_{\mathrm{txt}} = \mathrm{Mean}(\mathbf{v}^{(k)}), \;\mathbf{v}_{\mathrm{txt}} = \mathrm{SBERT}(\mathrm{Meta})$", ha="center", fontsize=8.5, color=C_TEXT_MUTED)

    # [4] Context & Z-Scores
    draw_rect(ax, 1250, 80, 270, 110, bg=C_FILL_ACCENT, border=C_LINE, lw=1.0, r=4)
    ax.text(1385, 165, "Interaction & Context", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(1385, 138, r"$\mathbf{c}_{\mathrm{ctx}} \in \mathbb{R}^{5}$", ha="center", fontsize=10, color=C_TEXT_MATH)
    ax.text(1385, 105, r"$[z_{\mathrm{cf}}, z_{\mathrm{bpr}}, z_{\mathrm{txt}}, \mathrm{pop}, \mathrm{hist}]$", ha="center", fontsize=8.5, color=C_TEXT_MUTED)

    # =========================================================================
    # 2. CONCATENATION BAR (y: 280 -> 325)
    # =========================================================================
    # Arrows up from 4 blocks to concat bar
    draw_arrow(ax, (235, 190), (235, 280))
    draw_arrow(ax, (575, 190), (575, 280))
    draw_arrow(ax, (990, 190), (990, 280))
    draw_arrow(ax, (1385, 190), (1385, 280))

    # Concat bar
    draw_rect(ax, 150, 280, 1300, 45, bg=C_WHITE, border=C_LINE, lw=1.2, r=4)
    ax.text(800, 302, r"$\mathbf{x}_0 = [\mathbf{u}_{\mathrm{ALS}} \parallel \mathbf{v}_{\mathrm{ALS}} \parallel \mathbf{u}_{\mathrm{BPR}} \parallel \mathbf{v}_{\mathrm{BPR}} \parallel \mathbf{u}_{\mathrm{txt}} \parallel \mathbf{v}_{\mathrm{txt}} \parallel \mathbf{c}_{\mathrm{ctx}}] \in \mathbb{R}^{1671}$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_TEXT_MATH)

    # Split arrows into Two Streams
    draw_arrow(ax, (460, 325), (460, 395), lw=1.2)
    draw_arrow(ax, (1140, 325), (1140, 395), lw=1.2)

    # =========================================================================
    # 3. DUAL-STREAM PARALLEL CORE (y: 395 -> 880)
    # =========================================================================
    # ----------------- STREAM A: DCN-V2 Cross Network (Left) -----------------
    draw_rect(ax, 150, 395, 620, 505, bg=C_FILL_PURPLE, border=C_LINE, lw=1.0, r=6, z=1)
    ax.text(175, 882, "Cross Network (DCN-V2)", fontsize=11, fontweight="bold", color=C_TEXT_MAIN)
    ax.text(750, 882, "3 Explicit Cross Layers", ha="right", fontsize=9, color=C_TEXT_MUTED)

    # Cross Layer 1 (y: 425 -> 530)
    draw_rect(ax, 180, 425, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(205, 508, "Cross Layer 1", fontsize=9.5, fontweight="bold")
    ax.text(720, 508, r"$\mathbf{W}_0 \in \mathbb{R}^{1671 \times 1671}$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(460, 475, r"$\mathbf{x}_1 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_0 \mathbf{x}_0) + \mathbf{x}_0$", fontsize=11, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(460, 443, r"Degree-2 explicit feature crosses ($\mathbf{x}_1 \in \mathbb{R}^{1671}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (460, 530), (460, 560))

    # Cross Layer 2 (y: 560 -> 665)
    draw_rect(ax, 180, 560, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(205, 643, "Cross Layer 2", fontsize=9.5, fontweight="bold")
    ax.text(720, 643, r"$\mathbf{W}_1 \in \mathbb{R}^{1671 \times 1671}$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(460, 610, r"$\mathbf{x}_2 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_1 \mathbf{x}_1) + \mathbf{x}_1$", fontsize=11, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(460, 578, r"Degree-3 explicit feature crosses ($\mathbf{x}_2 \in \mathbb{R}^{1671}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (460, 665), (460, 695))

    # Cross Layer 3 (y: 695 -> 800)
    draw_rect(ax, 180, 695, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(205, 778, "Cross Layer 3", fontsize=9.5, fontweight="bold")
    ax.text(720, 778, r"$\mathbf{W}_2 \in \mathbb{R}^{1671 \times 1671}$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(460, 745, r"$\mathbf{x}_3 = \mathbf{x}_0 \odot \tanh(\mathbf{W}_2 \mathbf{x}_2) + \mathbf{x}_2$", fontsize=11, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(460, 713, r"Degree-4 explicit feature crosses ($\mathbf{x}_3 \in \mathbb{R}^{1671}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (460, 800), (460, 825))

    # Readout A: Global Mean Pooling
    draw_rect(ax, 180, 825, 560, 42, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(460, 846, r"$\bar{x}_{\mathrm{cross}} = \frac{1}{D} \sum_{k=1}^{1671} x_{3,k} \in \mathbb{R}^1$",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_TEXT_MATH)

    # ----------------- STREAM B: Deep MLP Network (Right) -----------------
    draw_rect(ax, 830, 395, 620, 505, bg=C_FILL_MAIN, border=C_LINE, lw=1.0, r=6, z=1)
    ax.text(855, 882, "Deep MLP Network", fontsize=11, fontweight="bold", color=C_TEXT_MAIN)
    ax.text(1430, 882, "4 Fully-Connected Layers", ha="right", fontsize=9, color=C_TEXT_MUTED)

    # Dense 1 (y: 425 -> 530)
    draw_rect(ax, 860, 425, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(885, 508, "Dense Layer 1", fontsize=9.5, fontweight="bold")
    ax.text(1400, 508, r"$1671 \to 512$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(1140, 475, r"$\mathbf{h}_1 = \mathrm{Dropout}_{0.2}(\mathrm{ReLU}(\mathbf{W}_1 \mathbf{x}_0 + \mathbf{b}_1))$", fontsize=10.5, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(1140, 443, r"Linear projection + ReLU + 20% Dropout ($\mathbf{h}_1 \in \mathbb{R}^{512}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (1140, 530), (1140, 560))

    # Dense 2 (y: 560 -> 665)
    draw_rect(ax, 860, 560, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(885, 643, "Dense Layer 2", fontsize=9.5, fontweight="bold")
    ax.text(1400, 643, r"$512 \to 256$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(1140, 610, r"$\mathbf{h}_2 = \mathrm{Dropout}_{0.1}(\mathrm{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2))$", fontsize=10.5, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(1140, 578, r"Hidden abstraction + ReLU + 10% Dropout ($\mathbf{h}_2 \in \mathbb{R}^{256}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (1140, 665), (1140, 695))

    # Dense 3 (y: 695 -> 800)
    draw_rect(ax, 860, 695, 560, 105, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(885, 778, "Dense Layer 3", fontsize=9.5, fontweight="bold")
    ax.text(1400, 778, r"$256 \to 128$", ha="right", fontsize=8.5, color=C_TEXT_MUTED)
    ax.text(1140, 745, r"$\mathbf{h}_3 = \mathrm{ReLU}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3)$", fontsize=10.5, fontweight="bold", color=C_TEXT_MATH, ha="center")
    ax.text(1140, 713, r"Manifold convergence without dropout ($\mathbf{h}_3 \in \mathbb{R}^{128}$)", fontsize=8.5, color=C_TEXT_MUTED, ha="center")

    draw_arrow(ax, (1140, 800), (1140, 825))

    # Readout B: Linear Layer
    draw_rect(ax, 860, 825, 560, 42, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(1140, 846, r"$s_{\mathrm{deep}} = \mathbf{w}_4^T \mathbf{h}_3 + b_4 \in \mathbb{R}^1$",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_TEXT_MATH)

    # =========================================================================
    # 4. TOP: COMBINATION, LOSS & RANKING (y: 920 -> 1060)
    # =========================================================================
    # Operator circle at center (800, 930)
    draw_op(ax, 800, 930, "+", radius=18, bg=C_FILL_ORANGE, border=C_LINE, fs=16)

    # Clean orthogonal routing from Stream A and Stream B to operator
    draw_ortho(ax, [(460, 867), (460, 930), (782, 930)])
    ax.text(620, 942, r"$\bar{x}_{\mathrm{cross}}$", fontsize=10.5, fontweight="bold", ha="center")

    draw_ortho(ax, [(1140, 867), (1140, 930), (818, 930)])
    ax.text(980, 942, r"$s_{\mathrm{deep}}$", fontsize=10.5, fontweight="bold", ha="center")

    # Final Score Box directly above Addition operator
    draw_rect(ax, 660, 985, 280, 50, bg=C_FILL_ORANGE, border=C_LINE, lw=1.2, r=4)
    ax.text(800, 1010, r"$\hat{s}(u, i) = s_{\mathrm{deep}} + \bar{x}_{\mathrm{cross}}$",
            ha="center", va="center", fontsize=11, fontweight="bold", color=C_TEXT_MAIN)
    draw_arrow(ax, (800, 948), (800, 985))

    # Left: Training Loss (Listwise Sampled Softmax)
    draw_rect(ax, 150, 945, 480, 130, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(170, 1058, "Training Objective: Listwise Softmax", fontsize=9.5, fontweight="bold")
    ax.text(390, 1022, r"$\mathcal{L} = -\log \frac{\exp(\hat{s}(u, i^+) / \tau)}{\sum_{j \in \mathcal{C}_u} \exp(\hat{s}(u, j) / \tau)}$",
            ha="center", fontsize=11, fontweight="bold", color=C_TEXT_MATH)
    ax.text(390, 966, r"$\tau = 0.20, \quad \mathcal{C}_u = \{i^+\} \cup \{i^-_1, \dots, i^-_{40}\}$",
            ha="center", fontsize=8.5, color=C_TEXT_MUTED)

    draw_ortho(ax, [(660, 1010), (630, 1010)])

    # Right: Inference Top-K Ranking
    draw_rect(ax, 970, 955, 480, 115, bg=C_WHITE, border=C_LINE, lw=1.0, r=4)
    ax.text(990, 1048, "Inference & Ranking: Protocol 1+99", fontsize=9.5, fontweight="bold")
    ax.text(1210, 1005, r"$\hat{\mathbf{Y}} = \mathrm{argsort}_{i \in \mathcal{U}_{100}}(\hat{s}(u, i))[:10]$",
            ha="center", fontsize=10.5, fontweight="bold", color=C_TEXT_MATH)
    ax.text(1210, 972, r"Recall@10 = 0.9004   $\vert$   NDCG@10 = 0.7305",
            ha="center", fontsize=8.8, fontweight="bold", color=C_TEXT_MAIN)

    draw_ortho(ax, [(940, 1010), (970, 1010)])

    # =========================================================================
    # QA CHECK: Verify 0 collisions
    # =========================================================================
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
                overlaps.append((repr(t1.get_text()[:30]), repr(t2.get_text()[:30])))

    print(f"Total Text Elements: {len(txts)}")
    print(f"Collision Count: {len(overlaps)}")
    if overlaps:
        for o1, o2 in overlaps:
            print(f"  COLLISION: {o1} <---> {o2}")

    out_png = OUT_DIR / "fig_architecture_authentic_paper.png"
    out_svg = OUT_DIR / "fig_architecture_authentic_paper.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Authentic Paper Diagram generated:\n  PNG: {out_png}\n  SVG: {out_svg}")
    return len(overlaps)

if __name__ == "__main__":
    build_paper_diagram()
