# Yêu Cầu Cài Đặt & Chạy Demo — Deep Hybrid Recommender

Tài liệu tóm tắt **tất cả yêu cầu** (nơi lưu code/dữ liệu, phần cứng, thư viện và lệnh chạy) để pull về và chạy demo trên máy mới.

---

## 1. Link Download Trực Tiếp

- **Code (GitHub Repo)**: https://github.com/TnClync/DATN
- **Code (Tải file `.zip` trực tiếp)**: https://github.com/TnClync/DATN/archive/refs/heads/main.zip
- **Dữ liệu & Model Artifacts (Hugging Face, ~3.9 GB)**: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data
- **Duyệt & tải từng file artifact (Hugging Face)**: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main
- **Kaggle Kernels (nơi train & build metadata v4)**: https://www.kaggle.com/minhteonguyn

---

## 2. Dữ liệu & Code đang lưu ở đâu?

| Thành phần | Nơi lưu trữ | Cách pull về |
|---|---|---|
| **Source code + Frontend build** | GitHub: https://github.com/TnClync/DATN | `git clone` / `git pull origin main` |
| **Model & Dữ liệu demo (~3.9 GB)** | Hugging Face: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data | `python scripts/download_demo_artifacts.py` |
| **Metadata v4 đầy đủ (7.6 GB, tuỳ chọn)** | Build từ Kaggle `nguynteo/rebuild-item-metadata-datn` (hoặc chép trực tiếp) | Ghi đè vào `artifacts/item_metadata.db` |
| **SBERT 768-d cho `early_fusion_v3` (~3.8 GB, tuỳ chọn)** | Chép trực tiếp / Kaggle artifact | Đặt vào `artifacts/sbert/sbert_item_embeddings_768_f16.npy` |

> **Lưu ý:**
> - Bản trên Hugging Face (~3.9 GB) đã đủ để chạy demo với các model (`als`, `bpr`, `sbert`, `late_fusion`, `light_gated`, `deep_early`, ...).
> - Nếu thiếu `sbert_item_embeddings_768_f16.npy`, `early_fusion_v3` sẽ báo `unavailable`, các model khác vẫn hoạt động bình thường.

---

## 3. Yêu cầu hệ thống

- **Python**: `3.10+` (đã test tốt trên `3.10` / `3.11`)
- **RAM**: tối thiểu `8 GB` (khuyến nghị `16 GB`)
- **Ổ cứng trống**: tối thiểu `6 GB` (hoặc `15 GB` nếu dùng thêm metadata v4 + SBERT 768-d)
- **GPU**: không bắt buộc (demo inference chạy tối ưu trên CPU với `float16 mmap`)
- **Node.js**: không bắt buộc (frontend đã build sẵn tại `app/frontend/dist/`)

---

## 4. Thư viện Python (`requirements.txt`)

- `numpy>=1.26`, `pandas>=2.0`, `pyarrow>=15.0`, `scipy>=1.11`
- `implicit>=0.7`, `sentence-transformers>=2.7`, `faiss-cpu>=1.8`, `torch>=2.2`
- `fastapi>=0.110`, `uvicorn>=0.29`, `pydantic>=2.6`
- `huggingface_hub>=0.23`, `tqdm>=4.66`

Chỉ demo inference thì dừng ở đây. Muốn tái lập báo cáo (train RGH, sinh hình/docx) hoặc chạy test: `pip install -r requirements-dev.txt`.

---

## 5. Các bước Pull về & Chạy Demo

### Bước 1: Pull code
```bash
git clone https://github.com/TnClync/DATN.git
cd DATN
```
*(Nếu đã clone trước đó: `git pull origin main`)*

### Bước 2: Tạo môi trường & cài thư viện
**Khuyên dùng (`uv`):**
```bash
uv sync
# (Tuỳ chọn) cài thêm dev/test/report: uv sync --extra dev
```

**Hoặc dùng `pip` truyền thống:**
*Linux / macOS:*
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 3: Pull dữ liệu & model từ Hugging Face
```bash
python scripts/download_demo_artifacts.py
```

### Bước 4: Chạy Web Demo
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt:
- **Web UI**: http://localhost:8000
- **API Docs (Swagger)**: http://localhost:8000/docs

*(Hoặc test nhanh qua CLI: `python scripts/run_demo.py --customer-id 12345 --top-k 10`)*
