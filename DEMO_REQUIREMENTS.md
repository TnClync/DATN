# Hướng dẫn tải & chạy demo — Deep Hybrid Recommender

> Cập nhật theo repo `main` (offline demo chốt `listwise_mlp_3b_sbert`; realtime `/recommend` dùng `listwise_mlp_10ep`). Frontend đã build sẵn trong `app/frontend/dist/`, không cần Node.js. Xem thêm `README.md` về artifact local cần có.

## 1. Yêu cầu

| Thành phần | Tối thiểu | Khuyến nghị |
|---|---|---|
| Python | 3.10+ | 3.10 / 3.11 |
| Git + Git LFS | bắt buộc (để kéo artifact) | — |
| RAM | 8 GB | 16 GB |
| Disk trống | ~25 GB (16 GB LFS + 8,1 GB metadata) | 30 GB |
| GPU | không cần (inference CPU, float16 mmap) | — |

## 2. Tải code + artifact LFS (~16 GB)

```bash
git lfs install
git clone https://github.com/TnClync/DATN.git
cd DATN
# Nếu đã clone trước khi cài LFS:
git lfs pull
```

LFS kéo tự động các file cần cho demo: `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy`, `Kaggle/outputs/als_clean_test_scores_fp16.npy`, `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`, `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`, `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`, `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`, `model_demo/listwise_mlp_10ep.pt`, ...

## 3. Cài thư viện Python

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
# Hoặc dùng uv: uv sync
```

## 4. Tải metadata sản phẩm từ Hugging Face (~8,1 GB, chỉ 1 lần)

Repo: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/artifacts

Chỉ cần `item_metadata.db` (8,1 GB, ảnh/title thật). `user_history.db` (358 MB) là tuỳ chọn, để `/recommend` có history mặc định; UI mới đã cho nhập history trực tiếp nên có hoặc không đều chạy.

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
repo = "Clync/datn-deep-hybrid-recommender-data"
for name in ("item_metadata.db", "user_history.db"):
    p = hf_hub_download(repo_id=repo, filename=f"artifacts/{name}", repo_type="dataset")
    shutil.copy(p, f"app/artifacts_combined/{name}")
    print("ok", name)
PY
```

Nếu HF bị chặn: tải thủ công 2 file ở link trên rồi chép vào `app/artifacts_combined/`.

## 5. Chạy demo

```bash
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --app-dir app
```

- Web UI: http://localhost:8000 (hoặc http://localhost:8000/demo.html)
- Swagger: http://localhost:8000/docs
- Kiểm tra: http://localhost:8000/health

## 6. Cách dùng

- **Tab Model Demo**: top-10 của ALS, SASRec và `listwise_mlp_3b_sbert` (offline, có SBERT) trên cùng một user/ứng viên.
- **Tab Gợi ý**: nhập từ 5 item ID trở lên → listwise (ALS+SASRec); dưới 5 → mostpop. Click vào sản phẩm trong kết quả sẽ đổi lịch sử và chấm lại.
- API nhanh:

```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"history":[0,1,2,3,4],"model":"best","k":10}'
```

## 7. Khắc phục sự cố

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `FileNotFoundError: Kaggle/...` | Chưa kéo LFS | `git lfs pull` |
| Ảnh/title không hiện | Thiếu `item_metadata.db` | Làm lại bước 4 |
| `ModuleNotFoundError: torch` | Chưa cài deps | `pip install -r requirements.txt` |
| Port 8000 bận | Process khác | Đổi `--port 8001` |
| Tải HF chậm | Mạng | Tải thủ công từ link datasets ở trên |

## Liên kết

- Code: https://github.com/TnClync/DATN
- Artifact: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data
- Kết quả sạch: `Kaggle/outputs/fusion_clean_report.json`, `model_demo/model_config.json`
- Sơ đồ xử lý dữ liệu: `docs/results/data_pipeline.md`, `docs/assets/data_pipeline.png`
