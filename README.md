# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai sâu (**Deep Hybrid Recommender**) cho dữ liệu Amazon Reviews Books & Electronics (~45,6M tương tác train, 22M users × 3,7M items). Train trên Kaggle, triển khai demo nhẹ trên CPU với **8 GB RAM** (`float16` + `mmap` + FAISS).

---

## Cài đặt & Chạy Demo nhanh (trên máy mới)

> Chi tiết phần cứng và danh sách artifact xem thêm tại [DEMO_REQUIREMENTS.md](DEMO_REQUIREMENTS.md).

### 1. Clone repo
```bash
git clone https://github.com/TnClync/DATN.git
cd DATN
```

### 2. Cài thư viện (Khuyên dùng `uv`)
```bash
uv sync
# (Tuỳ chọn) nếu muốn chạy test / script báo cáo: uv sync --extra dev
```
<details>
<summary>Hoặc dùng <code>pip</code> truyền thống</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
</details>

### 3. Tải model & dữ liệu demo (~3,9 GB từ Hugging Face)
```bash
uv run python scripts/download_demo_artifacts.py
```
*(Nếu muốn chạy cả mô hình chính `early_fusion_v3` ở local, cần bổ sung thêm `artifacts/sbert/sbert_item_embeddings_768_f16.npy`, `artifacts/early_fusion_v3/early_fusion_v3.pt`, và `artifacts/item_popularity.npy`; nếu thiếu thì các model `als`, `bpr`, `sbert`, `late_fusion`, `light_gated`, `deep_early` vẫn chạy bình thường.)*

### 4. Chạy Demo
```bash
# Chạy Web Demo (giao diện đã build sẵn tại app/frontend/dist/)
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt:
* **Web UI:** http://localhost:8000
* **API Docs (Swagger):** http://localhost:8000/docs

Hoặc test nhanh qua CLI:
```bash
uv run python scripts/run_demo.py --customer-id 12345 --top-k 10
```

---

## Các mô hình chính
* **Early Fusion V3 (DCN — mô hình chính):** Cross-network + Deep MLP trên vector 1671-d (ALS + BPR + SBERT 768-d metadata/review + z-scores + popularity/history), train với listwise sampled softmax (**Recall@10 = 0.9004**, **NDCG@10 = 0.7305**, N=5000).
* **Late Fusion V3:** Tổ hợp tuyến tính ALS + BPR + SBERT 768-d (`0.35 / 0.35 / 0.30`).
* **Deep Hybrids khác:** `Light Gated`, `Deep Early`, `Graph Light Gated`, `Two-Tower`, `Transformer Fusion`, `Two-Stage Retrieval`.
* **Baselines:** `ALS`, `BPR`, `SBERT + FAISS`.

## Cấu trúc thư mục
```text
src/
  config.py            # đường dẫn & hằng số
  data.py              # load parquet, build CSR matrix
  metrics.py           # HR@K, Recall@K, NDCG@K, MRR
  models/              # cf, sbert, late_fusion, two_stage, gated_fusion, early_fusion, graph_models
  serving/pipeline.py  # inference 8GB-friendly (mmap + FAISS)
  api/main.py          # FastAPI backend
scripts/
  download_demo_artifacts.py
  run_demo.py
  pipeline/            # 01..11 pipeline local
  report_tools/        # vẽ biểu đồ, xuất docx/html
  experiments/         # thử nghiệm & thống kê
kaggle/                # các kernel train & eval trên Kaggle
app/frontend/          # React UI (Vite) — đã build sẵn vào dist/
tests/                 # unit tests (uv run pytest tests/)
docs/                  # báo cáo, tài liệu bảo vệ, kiến trúc
```
