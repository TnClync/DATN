# Hướng dẫn tải dữ liệu và chạy demo

## 1. Giải nén source code

```bash
unzip 02_SourceCode/DATN_source_73fd664.zip -d DATN
cd DATN
```

## 2. Tải dữ liệu/artifact

### 2.1. Artifact model (bắt buộc, ~16 GB, đặt đúng đường dẫn)

Các file `.npy/.npz/.pt` lớn nằm trong **Git LFS** của repo: https://github.com/TnClync/DATN (không có trên Hugging Face).

Cách tải đúng (cần Git + Git LFS):

```bash
git lfs install
git clone https://github.com/TnClync/DATN.git
cd DATN
git lfs pull
```

Các file cần có:

| File | Đặt tại | Mục đích |
|---|---|---|
| `sasrec_clean_test_scores_fp16.npy` | `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy` | Điểm SASRec precompute (demo offline) |
| `als_clean_test_scores_fp16.npy` | `Kaggle/outputs/als_clean_test_scores_fp16.npy` | Điểm ALS precompute (demo offline) |
| `sbert_test_scores_fp16.npy` | `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy` | Điểm SBERT precompute (demo offline 3 nhánh) |
| `listwise_mlp_3b_sbert.pt` | `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt` | Trọng số model chốt 3 nhánh |
| `prepped_Books_Electronics_m0.npz` | `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` | Dữ liệu prep/split/candidate |
| `als_item_factors_aligned.npy` | `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy` | ALS factors cho realtime |
| `best_sasrec_Books_Electronics_1plus100_full.pt` | `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt` | Checkpoint SASRec cho realtime |
| `listwise_mlp_10ep.pt` | `model_demo/listwise_mlp_10ep.pt` | Reranker 2 nhánh fallback |

> Nếu chỉ có zip source (không clone git): vẫn cần lấy các file LFS trên từ repo GitHub bằng `git lfs pull` (trình duyệt web không tải được nội dung LFS pointer).

### 2.2. Metadata + SBERT embedding (từ Hugging Face)

| File | Bắt buộc | Link tải trực tiếp | Đặt tại |
|---|---|---|---|
| `item_metadata.db` (8,1 GB) | Có (ảnh/tên thật) | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db | `app/artifacts_combined/item_metadata.db` |
| `user_history.db` (358 MB) | Tuỳ chọn | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db | `app/artifacts_combined/user_history.db` |
| `sbert_item_embeddings_f16.npy` (682 MB) | Để `/recommend` dùng thêm nhánh SBERT (3 nhánh) | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy | `artifacts/sbert/sbert_item_embeddings_f16.npy` |

### 2.3. Dữ liệu gốc / dữ liệu huấn luyện (không cần cho demo)

- Nguồn gốc: https://nijianmo.github.io/amazon/index.html (Amazon Review Data 2018, Books + Electronics, 5-core)
- `New Data/` đã xử lý (~15 GB): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data
- Tham khảo Kaggle: https://www.kaggle.com/datasets/minhteonguyn/data-prep, https://www.kaggle.com/datasets/nguynteo/mateea

## 3. Cài môi trường

Yêu cầu: Python 3.10+.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 4. Chạy demo

```bash
cd app
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Mở:
- Web UI: http://localhost:8000
- Demo model chốt offline (3 nhánh): http://localhost:8000/demo/clean?n=10&offset=0&model=3b
- Swagger: http://localhost:8000/docs

CLI (không cần chạy server):

```bash
python scripts/demo_clean_rerank.py --n 10
```

## 5. Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `/demo/clean` trả `ok: false` | Thiếu artifact | Kiểm tra lại mục 2.1 |
| Không hiện ảnh/tên sản phẩm | Thiếu `item_metadata.db` | Tải mục 2.2 |
| `ModuleNotFoundError` | Chưa cài deps | `pip install -r requirements.txt` |
| Port 8000 bận | Cổng đang dùng | Đổi `--port 8001` |
