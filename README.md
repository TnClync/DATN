# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai cho **Amazon Reviews 2018 (Books + Electronics, 5-core)**.  
Model chốt (offline 1+100, seed 2027, `N = 2.428.022`): **`listwise_mlp_3b_sbert`** (ALS + SASRec + SBERT, 14 đặc trưng, 1.025 tham số) — **HR@10 `0.8009` / NDCG@10 `0.6122`**.

![Demo UI](docs/assets/demo_ui.png)

> **Cấu trúc lưu trữ rõ ràng:**
> * **GitHub ([`TnClync/DATN`](https://github.com/TnClync/DATN)):** chỉ chứa **code demo**, scripts, notebooks/kernels, báo cáo & file cấu hình nhỏ.
> * **Hugging Face ([`Clync/datn-deep-hybrid-recommender-data`](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data)):** chứa toàn bộ **dữ liệu (`New Data/`), model & score precompute (`models/`), DB & SBERT (`artifacts/`), và kết quả thực nghiệm (`results/`)**.

> **Yêu cầu máy chạy demo:** Python 3.10+, 8 GB RAM (khuyến nghị 16 GB), ~15 GB dung lượng trống, inference CPU (không cần GPU). Frontend đã build sẵn ở `app/frontend/dist/`, không cần Node.js.

---

## 1) Setup & Chạy Demo (4 bước)

```bash
# Bước 1: Clone repo code
git clone https://github.com/TnClync/DATN.git
cd DATN

# Bước 2: Cài môi trường Python
uv sync
# (hoặc: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)

# Bước 3: Tải toàn bộ dữ liệu + model chạy demo từ Hugging Face (tự bỏ qua file đã có)
uv run python scripts/download_demo_data.py

# Bước 4: Chạy server demo
uv run uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt:
* **Web UI:** http://localhost:8000
* **API docs (Swagger):** http://localhost:8000/docs
* **Health check:** http://localhost:8000/health
* **Offline 3 nhánh (model chốt):** http://localhost:8000/demo/clean?n=10&offset=0&model=3b (`model=2b` để xem bản 2 nhánh)

Chạy thử bằng CLI (không cần mở web):
```bash
uv run python scripts/demo_clean_rerank.py --n 10
uv run python scripts/demo_clean_rerank.py --n 10 --model-2b
```

---

## 2) Dữ liệu & Model trên Hugging Face

Tất cả file lớn được sắp xếp gọn tại [Clync/datn-deep-hybrid-recommender-data](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data):

| Thư mục trên HF | Nội dung |
|---|---|
| `New Data/` | Dữ liệu Amazon Books + Electronics 5-core đã xử lý (`Interactions_5core/`, `Metadata/`, `5core_prepped/`) |
| `artifacts/` | `item_metadata.db` (930.677 item), `user_history.db`, `sbert/sbert_item_embeddings_f16.npy`, `sbert_fusion_suite/` (**model chốt `listwise_mlp_3b_sbert.pt`**) |
| `models/` | Gom theo từng bước pipeline: `01_data_prep/`, `02_als/`, `03_sasrec/`, `04_bpr/`, `05_sbert/`, `06_rerank_2branch/`, `07_hybrid_bpr/` |
| `results/` | Toàn bộ JSON metrics, CI95, `history.csv`, log huấn luyện & audit chống leak |

Nếu muốn tải thủ công thêm nhóm BPR:
```bash
uv run python scripts/download_demo_data.py --include-bpr
```

---

## 3) Cách dùng giao diện Demo

* **Tab Model Demo (`/demo/clean`):** so sánh Top-10 của **ALS**, **SASRec** và **`listwise_mlp_3b_sbert`** trên cùng user và tập ứng viên `1+100`.
* **Tab Gợi ý (`/recommend`):** nhập từ 5 item ID trở lên → hệ thống chấm realtime (ALS + SASRec + SBERT, tự fallback 2 nhánh nếu thiếu embedding SBERT); dưới 5 → `mostpop`. Click sản phẩm để đổi lịch sử và chấm lại.

Ví dụ gọi API trực tiếp:
```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"history":[0,1,2,3,4],"model":"best","k":10}'
```

---

## 4) Khắc phục sự cố

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `/demo/clean` trả `ok: false` | Thiếu file score hoặc model | Chạy lại `uv run python scripts/download_demo_data.py` |
| Không hiện ảnh / tên sản phẩm | Thiếu `item_metadata.db` | Tải từ HF như bước 3 |
| `ModuleNotFoundError: torch` | Chưa cài package | `uv sync` hoặc `pip install -r requirements.txt` |
| Port 8000 bận | Đã có process khác dùng | Đổi `--port 8001` |

---

## 5) Tài liệu & Cấu trúc code

* [MODEL_GUIDE.md](MODEL_GUIDE.md) — bản đồ đầy đủ: model nào · file nào dùng làm gì · nguồn Kaggle/HF · cách chạy lại.
* [Kaggle/notebooks/README.md](Kaggle/notebooks/README.md) — danh mục notebook trên 2 account Kaggle (`minhteonguyn`, `nguynteo`).
* [docs/results/README.md](docs/results/README.md) — tổng hợp kết quả đánh giá sạch & bằng chứng CI95.
