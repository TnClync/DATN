# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai cho Amazon Reviews (Books + Electronics). Model chốt (offline 1+100): `listwise_mlp_3b_sbert` (ALS + SASRec + SBERT, 14 features, 1.025 params, HR@10 0.8009 / NDCG@10 0.6122 trên báo cáo). `/demo/clean` rerank từ điểm precompute; `/recommend` realtime tính điểm ALS+SASRec trực tiếp (và dùng thêm SBERT nếu có `artifacts/sbert/sbert_item_embeddings_f16.npy` đúng ánh xạ 930,677 item, nếu thiếu thì fallback 2 nhánh).

![Demo UI](docs/assets/demo_ui.png)

> Yêu cầu: Python 3.10+, Git + Git LFS, 8 GB RAM (16 GB khuyến nghị), ~20 GB disk, inference CPU (không cần GPU). Frontend đã build sẵn ở `app/frontend/dist/`, không cần Node.js.

## 1) Cài đặt

```bash
git lfs install
git clone https://github.com/TnClync/DATN.git
cd DATN
git lfs pull            # ~6 GB artifact LFS
uv sync                 # hoặc: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 2) Tải dữ liệu / artifacts

Không cần script riêng: toàn bộ dữ liệu chạy demo tải được qua **2 nguồn** sau (`git lfs` + Hugging Face). Dữ liệu thô để huấn luyện lại là tuỳ chọn (mục 3).

### 2.1) Artifact demo qua Git LFS (~6 GB, bắt buộc)

Nguồn: [github.com/TnClync/DATN](https://github.com/TnClync/DATN). Repo git chỉ chứa file pointer `.npy/.npz/.pt` (bấm vào file trên GitHub sẽ chỉ thấy pointer, không tải được nội dung thật); chạy lệnh này để kéo nội dung (nếu đã clone trước khi cài LFS thì chỉ cần `git lfs pull`):

```bash
git lfs install
git lfs pull
git lfs ls-files --size | head        # kiểm tra đã có nội dung thật
```

| Mục đích | File tải về từ LFS |
|---|---|
| Offline `/demo/clean` (3 nhánh, chốt) | `Kaggle/outputs/{sasrec,als}_clean_test_scores_fp16.npy`, `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`, `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`, `Kaggle/outputs/sasrec_clean_test_cands_i32.npy` |
| Realtime `/recommend` | `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`, `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`, `model_demo/listwise_mlp_10ep.pt` |

### 2.2) Metadata + SBERT embedding từ Hugging Face

Nguồn: [HF dataset · Clync/datn-deep-hybrid-recommender-data](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data)

| File | Kích thước | Bắt buộc | Link tải trực tiếp |
|---|---:|---|---|
| `app/artifacts_combined/item_metadata.db` | 8,1 GB | Có (ảnh/tên thật) | [item_metadata.db](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db) |
| `app/artifacts_combined/user_history.db` | 358 MB | Tuỳ chọn | [user_history.db](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db) |
| `artifacts/sbert/sbert_item_embeddings_f16.npy` | 682 MB | Để `/recommend` dùng thêm nhánh SBERT (3 nhánh) | [sbert_item_embeddings_f16.npy](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy) |

Thiếu `item_metadata.db` thì API vẫn chạy nhưng không có ảnh/tên thật. Thiếu SBERT embedding (hoặc sai ánh xạ/shape) thì `/recommend` tự fallback 2 nhánh.

Cách 1 (khuyến nghị, tự động):

```bash
python scripts/download_demo_data.py
```

Script tải đúng 3 file HF vào đúng đường dẫn (bỏ qua file đã có) và tải `sbert_clean_test_scores_fp16.npy` (bản clean) từ Kaggle `minhteonguyn/sbertclean-eval`. File này đã có sẵn trong Git LFS, bước Kaggle chỉ để đối chiếu.

> Không có Kaggle API vẫn chạy demo bình thường. Nếu cần bản gốc, tải thủ công file `sbert_clean_test_scores_fp16.npy` từ https://www.kaggle.com/datasets/minhteonguyn/sbertclean-eval và chép vào `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`.

Cách 2 (không cần Python): bấm link tải trực tiếp ở bảng trên, rồi chép vào đúng đường dẫn.

### 2.3) Dữ liệu gốc / dữ liệu huấn luyện (chỉ cần nếu tự huấn luyện lại)

Không cần cho demo. Nguồn gốc: **Amazon Review Data (2018)**, Ni et al. — https://nijianmo.github.io/amazon/index.html (tải dữ liệu review đầy đủ của *Books* và *Electronics*; bước lọc 5-core do nhóm tự làm).

- **`New Data/` trên Hugging Face (~16 GB):** https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data

| Thư mục | Loại | Nội dung |
|---|---|---|
| `Interactions_5core/` | Đã xử lý | 37.356.341 tương tác sau lọc 5-core hai chiều (200 file parquet) |
| `5core_prepped/5core_prepped/` | Đã xử lý, **dùng để train/đánh giá** | Tập train/val/test của Books và Electronics (~0,55 GB) |
| `Metadata/` | Gốc | `meta_Books.json`, `meta_Electronics.json`: mô tả sản phẩm (~15 GB) |
| `dataset_statistics.json`, `kcore_history.json` | Thống kê | Số liệu trước/sau lọc và từng vòng 5-core |

- Dữ liệu tham khảo trên Kaggle:

| Dataset | Link | Dùng cho |
|---|---|---|
| [minhteonguyn/data-prep](https://www.kaggle.com/datasets/minhteonguyn/data-prep) | 0,55 GB | ánh xạ `item_idx` 1..930.677, split chuẩn |
| [nguynteo/mateea](https://www.kaggle.com/datasets/nguynteo/mateea) | — | metadata sản phẩm `combined_cb_prep/meta_text.parquet` |
| [minhteonguyn/sbertclean-eval](https://www.kaggle.com/datasets/minhteonguyn/sbertclean-eval) | — | SBERT clean eval output (embedding/score 930,677 item) |
| [nguynteo/sact](https://www.kaggle.com/models/nguynteo/sact) | — | model SBERT/SACT dùng trong kernel SBERT clean |

Tải bằng CLI (cần `KAGGLE_API_TOKEN` hoặc `~/.kaggle/kaggle.json`; đã có `kaggle` trong `requirements.txt`):

```bash
kaggle datasets download -d minhteonguyn/data-prep -p "New Data" --unzip
kaggle datasets download -d nguynteo/mateea -p "New Data" --unzip
```

Xem `docs/results/data_pipeline.md` và `docs/architecture/data_split.md` để dựng lại split từ dữ liệu thô.

Chi tiết cấu hình/số liệu: `model_demo/model_config.json`, `model_demo/README.md`.

## 3) Chạy demo

```bash
uv run uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000
```

(hoặc `cd app && uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000`)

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
