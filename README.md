# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai cho Amazon Reviews (Books + Electronics). Model chốt offline: `listwise_mlp_3b_sbert` (ALS + SASRec + SBERT, 14 features, 1.025 params, HR@10 0.8009 / NDCG@10 0.6122).

## 1) Cài đặt

```bash
git clone https://github.com/TnClync/DATN.git
cd DATN
uv sync
# (tuỳ chọn) uv sync --extra dev
```

<details>
<summary>Hoặc dùng pip</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
</details>

## 2) Nguồn dữ liệu / artifacts

Toàn bộ artifact demo trong bảng dưới đã nằm trong Git LFS (~16 GB); clone xong chạy `git lfs pull` là đủ. Riêng `item_metadata.db` (ảnh/tên sản phẩm, 8,1 GB) không nằm trong git, tải theo [DEMO_REQUIREMENTS.md](DEMO_REQUIREMENTS.md).

| Mục đích | File cần có | Ghi chú |
|---|---|---|
| Offline demo `/demo/clean` (model chốt 3 nhánh) | `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy` | SASRec clean test scores |
|  | `Kaggle/outputs/als_clean_test_scores_fp16.npy` | ALS clean test scores |
|  | `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy` | SBERT clean test scores |
|  | `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt` | trọng số model chốt |
|  | `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` | metadata split/history |
|  | `model_demo/demo_products.json` | tên/ảnh sản phẩm demo |
| Realtime `/recommend` (2 nhánh) | `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy` | ALS item factors |
|  | `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt` | SASRec checkpoint |
|  | `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` | prepped data |
|  | `model_demo/listwise_mlp_10ep.pt` | trọng số 2 nhánh |

Chi tiết: `model_demo/model_config.json` và `model_demo/README.md`.

## 3) Chạy demo

```bash
# API + UI (chạy từ thư mục app/)
cd app
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Mở:
- Web UI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Demo model chốt (offline): http://localhost:8000/demo/clean?n=10&offset=0&model=3b

Offline CLI:

```bash
python scripts/demo_clean_rerank.py --n 10
python scripts/demo_clean_rerank.py --n 10 --model-2b
```

## Cấu trúc liên quan

- `app/src/api/main.py` — FastAPI endpoints.
- `app/src/serving/listwise_service.py` — realtime 2-branch serving.
- `app/src/models/early_mlp_reranker.py` — feature builder + listwise MLP.
- `app/frontend/` — React UI (build sẵn ở `app/frontend/dist/`).
- `model_demo/` — config, weights nhỏ, evidence, demo products.
- `docs/results/` — báo cáo và số liệu.
