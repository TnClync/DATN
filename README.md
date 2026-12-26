# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai cho Amazon Reviews (Books + Electronics). Model chốt offline: `listwise_mlp_3b_sbert` (ALS + SASRec + SBERT, 14 features, 1.025 params, HR@10 0.8009 / NDCG@10 0.6122). Realtime `/recommend` dùng `listwise_mlp_10ep` (2 nhánh, 9 features).

> Yêu cầu: Python 3.10+, Git + Git LFS, 8 GB RAM (16 GB khuyến nghị), ~25 GB disk, inference CPU (không cần GPU). Frontend đã build sẵn ở `app/frontend/dist/`, không cần Node.js.

## 1) Cài đặt

```bash
git lfs install
git clone https://github.com/TnClync/DATN.git
cd DATN
git lfs pull            # ~16 GB artifact LFS
uv sync                 # hoặc: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 2) Dữ liệu / artifacts

Toàn bộ artifact demo nằm trong Git LFS (~16 GB), `git lfs pull` là đủ:

| Mục đích | File |
|---|---|
| Offline `/demo/clean` (3 nhánh, chốt) | `Kaggle/outputs/{sasrec,als}_clean_test_scores_fp16.npy`, `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`, `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` |
| Realtime `/recommend` (2 nhánh) | `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`, `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`, `model_demo/listwise_mlp_10ep.pt` |
| Tên/ảnh sản phẩm UI | `model_demo/demo_products.json` + `app/artifacts_combined/item_metadata.db` (xem dưới) |

`item_metadata.db` (8,1 GB, ảnh/title thật) **không nằm trong git**, tải 1 lần từ [Hugging Face](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/artifacts):

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
repo = "Clync/datn-deep-hybrid-recommender-data"
for name in ("item_metadata.db", "user_history.db"):  # user_history.db tuỳ chọn
    p = hf_hub_download(repo_id=repo, filename=f"artifacts/{name}", repo_type="dataset")
    shutil.copy(p, f"app/artifacts_combined/{name}")
    print("ok", name)
PY
```

Chi tiết cấu hình/số liệu: `model_demo/model_config.json`, `model_demo/README.md`.

## 3) Chạy demo

```bash
cd app
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

- Web UI: http://localhost:8000 · Swagger: http://localhost:8000/docs · Health: http://localhost:8000/health
- Model chốt (offline): http://localhost:8000/demo/clean?n=10&offset=0&model=3b (`model=2b` để xem lại 2 nhánh)

CLI offline:

```bash
python scripts/demo_clean_rerank.py --n 10
python scripts/demo_clean_rerank.py --n 10 --model-2b
```

## 4) Cách dùng

- **Tab Model Demo**: top-10 của ALS, SASRec và `listwise_mlp_3b_sbert` trên cùng user/ứng viên (1+100).
- **Tab Gợi ý**: nhập từ 5 item ID trở lên → listwise 2 nhánh; dưới 5 → mostpop. Click sản phẩm để đổi lịch sử và chấm lại.
- API nhanh:

```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"history":[0,1,2,3,4],"model":"best","k":10}'
```

## 5) Khắc phục sự cố

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `/demo/clean` trả `ok: false` | Thiếu artifact LFS | `git lfs pull` |
| Ảnh/title không hiện | Thiếu `item_metadata.db` | Tải như mục 2 |
| `ModuleNotFoundError: torch` | Chưa cài deps | `uv sync` / `pip install -r requirements.txt` |
| Port 8000 bận | Process khác | Đổi `--port 8001` |
| Tải HF chậm | Mạng | Tải thủ công tại link mục 2 |

## Liên kết

- Code: https://github.com/TnClync/DATN · Artifact: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data
- Kết quả: `Kaggle/outputs/fusion_clean_report.json`, `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`, `model_demo/model_config.json`
- Sơ đồ xử lý dữ liệu: `docs/results/data_pipeline.md`, `docs/assets/data_pipeline.png`
