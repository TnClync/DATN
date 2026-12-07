import base64
from pathlib import Path

art_dir = Path("/home/clyde/.gemini/antigravity/brain/257d16b3-122a-45b5-bf00-5bddbc77d045")
p_visual = Path("/home/clyde/DATN/docs/figures/fig_architecture_visual_network.png")
p_paper = Path("/home/clyde/DATN/docs/figures/fig_architecture_authentic_paper.png")

b64_visual = base64.b64encode(p_visual.read_bytes()).decode("utf-8")
b64_paper = base64.b64encode(p_paper.read_bytes()).decode("utf-8")

template = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sơ đồ kiến trúc Early Fusion V3 — Chuẩn NCKH & Đồ hoạ Trực quan</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .zoom-container {
      overflow: auto;
      max-height: 80vh;
      border-radius: 0.75rem;
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.05);
    }
    .zoom-img {
      transition: transform 0.15s ease-out;
      transform-origin: top center;
      width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }
  </style>
</head>
<body class="bg-slate-100 text-slate-800 p-4 font-sans antialiased">
  <div class="max-w-7xl mx-auto space-y-4">
    <!-- Header -->
    <div class="flex flex-col md:flex-row items-start md:items-center justify-between bg-white border border-slate-200 rounded-xl p-4 shadow-sm gap-3">
      <div>
        <div class="flex items-center gap-2 mb-1">
          <span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-50 text-blue-700 border border-blue-200">
            Chuẩn NCKH Top Conference (ACM RecSys, KDD, WWW)
          </span>
          <span class="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
            0 Lỗi Chữ Dính (Collision-Free)
          </span>
        </div>
        <h1 class="text-lg font-bold text-slate-900">Kiến trúc Mạng Deep Hybrid Recommender — Early Fusion V3</h1>
        <p class="text-xs text-slate-500">Mẫu trực quan như bài báo mạng: Tế bào embedding, ma trận W DCN-V2, nơ-ron tròn & mạng synapse MLP, xếp hạng Top-K</p>
      </div>

      <!-- Controls -->
      <div class="flex items-center gap-2 flex-wrap">
        <!-- Switch diagram style -->
        <div class="flex bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs font-medium">
          <button id="btn-visual" onclick="showDiagram('visual')" class="px-3 py-1.5 rounded-md bg-white text-blue-700 shadow-sm font-semibold transition">
            1. Đồ hoạ Trực quan (Neurons & Matrix)
          </button>
          <button id="btn-paper" onclick="showDiagram('paper')" class="px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 transition">
            2. Tối giản Báo cáo (Minimalist)
          </button>
        </div>

        <!-- Zoom Controls -->
        <div class="flex items-center bg-slate-100 border border-slate-300 rounded-lg p-0.5 shadow-inner">
          <button onclick="zoomOut()" class="px-3 py-1 text-xs font-bold text-slate-700 hover:bg-white rounded transition shadow-sm" title="Thu nhỏ">−</button>
          <span id="zoom-level" class="px-2.5 text-xs font-mono font-bold text-slate-700">100%</span>
          <button onclick="zoomIn()" class="px-3 py-1 text-xs font-bold text-slate-700 hover:bg-white rounded transition shadow-sm" title="Phóng to">+</button>
          <button onclick="resetZoom()" class="px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-white rounded transition border-l border-slate-200">Reset</button>
        </div>
      </div>
    </div>

    <!-- Image Display Container -->
    <div class="bg-white border border-slate-200 rounded-xl p-3 shadow-sm">
      <div class="zoom-container" id="scroll-wrapper">
        <img id="main-diagram" src="data:image/png;base64,__B64_VISUAL__" alt="Early Fusion V3 Architecture Diagram" class="zoom-img">
      </div>
    </div>

    <!-- Highlights Grid -->
    <div class="grid grid-cols-1 md:grid-cols-4 gap-3">
      <div class="bg-white border border-slate-200 rounded-lg p-3 shadow-sm">
        <div class="text-xs font-semibold text-blue-700 mb-1">Layer 1: Embedding Tế Bào</div>
        <p class="text-xs text-slate-600 leading-relaxed">Phân ô trực quan ALS (32-d), BPR (32-d), SBERT (768-d) & Context (5-d). Vector dense gộp: 1669 chiều.</p>
      </div>
      <div class="bg-white border border-slate-200 rounded-lg p-3 shadow-sm">
        <div class="text-xs font-semibold text-purple-700 mb-1">Stream A: DCN-V2 Feature Cross</div>
        <p class="text-xs text-slate-600 leading-relaxed">Hiển thị ma trận tương tác W, phép tích Hadamard ⊙, cộng dư ⊕ và identity loop rõ ràng từng bậc 2, 3, 4.</p>
      </div>
      <div class="bg-white border border-slate-200 rounded-lg p-3 shadow-sm">
        <div class="text-xs font-semibold text-indigo-700 mb-1">Stream B: Deep MLP Synapses</div>
        <p class="text-xs text-slate-600 leading-relaxed">Mô phỏng neuron tròn thực tế với mạng lưới synapse nối giữa 3 tầng ẩn (512, 256, 128) sang Linear Readout.</p>
      </div>
      <div class="bg-white border border-slate-200 rounded-lg p-3 shadow-sm">
        <div class="text-xs font-semibold text-emerald-700 mb-1">Top-K Serving & Loss</div>
        <p class="text-xs text-slate-600 leading-relaxed">Cột phân phối xác suất Listwise Softmax (1 Pos + 40 Neg) và thanh phân hạng Top-1..5 (Recall@10 = 0.9004).</p>
      </div>
    </div>

    <!-- File paths note -->
    <div class="flex items-center justify-between text-xs text-slate-500 px-2 py-1">
      <div>Đường dẫn file gốc trong đồ án: <code class="bg-slate-200 px-1 py-0.5 rounded text-slate-800 font-mono">docs/figures/fig_architecture_visual_network.png</code> (300 DPI) &amp; <code class="bg-slate-200 px-1 py-0.5 rounded text-slate-800 font-mono">.svg</code></div>
      <div>TikZ code có sẵn tại: <code class="bg-slate-200 px-1 py-0.5 rounded text-slate-800 font-mono">docs/figures/model_early_fusion_tikz.tex</code></div>
    </div>
  </div>

  <script>
    let currentZoom = 1.0;
    const imgEl = document.getElementById("main-diagram");
    const zoomText = document.getElementById("zoom-level");
    const b64Visual = "data:image/png;base64,__B64_VISUAL__";
    const b64Paper = "data:image/png;base64,__B64_PAPER__";

    function showDiagram(type) {
      const btnVisual = document.getElementById("btn-visual");
      const btnPaper = document.getElementById("btn-paper");
      if (type === "visual") {
        imgEl.src = b64Visual;
        btnVisual.className = "px-3 py-1.5 rounded-md bg-white text-blue-700 shadow-sm font-semibold transition";
        btnPaper.className = "px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 transition";
      } else {
        imgEl.src = b64Paper;
        btnPaper.className = "px-3 py-1.5 rounded-md bg-white text-blue-700 shadow-sm font-semibold transition";
        btnVisual.className = "px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 transition";
      }
      resetZoom();
    }

    function applyZoom() {
      imgEl.style.transform = "scale(" + currentZoom + ")";
      zoomText.textContent = Math.round(currentZoom * 100) + "%";
    }

    function zoomIn() {
      if (currentZoom < 2.5) {
        currentZoom += 0.15;
        applyZoom();
      }
    }

    function zoomOut() {
      if (currentZoom > 0.4) {
        currentZoom -= 0.15;
        applyZoom();
      }
    }

    function resetZoom() {
      currentZoom = 1.0;
      applyZoom();
    }
  </script>
</body>
</html>
"""

html = template.replace("__B64_VISUAL__", b64_visual).replace("__B64_PAPER__", b64_paper)
out_file = art_dir / "model_diagram_nckh.html"
out_file.write_text(html, encoding="utf-8")
print(f"Updated HTML artifact: {out_file} ({len(html)} bytes)")
