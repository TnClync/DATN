# Đồ án tốt nghiệp: Hybrid Deep Learning-Based Recommendation cho E-Commerce

**Đề tài:** Developing a Hybrid Deep Learning-Based Recommendation Model for E-Commerce  
**Sinh viên:** Nguyễn Minh Tuấn (523H0191), Nguyễn Gia Nhật Khánh (523H0149)  
**GVHD:** TS. Hồ Thị Linh — Khoa CNTT, ĐH Tôn Đức Thắng

## 1. Mục tiêu

Xây dựng hệ thống gợi ý sản phẩm lai (collaborative + sequential + content) trên dữ liệu Amazon Reviews 2018 (Books & Electronics), đánh giá bằng giao thức 1+100 và demo rerank.

## 2. Dữ liệu

- Nguồn gốc: [Amazon Review Data 2018](https://nijianmo.github.io/amazon/index.html) (Ni et al.), 2 category Books + Electronics (5-core).
- Sau lọc 5-core 2 giai đoạn + leave-last-one-out theo thời gian: 33.800.272 tương tác, 930.677 item, 2.428.022 user test.
- Split: `rn=1` test, `rn=2` val, `rn>=3` train (train 28.648.452 / val 2.575.910 / test 2.575.910).

Chi tiết: `docs/results/data_pipeline.md`, `docs/architecture/data_split.md`.

## 3. Phương pháp

| Nhánh | Mô hình | Vai trò |
|---|---|---|
| Collaborative | ALS (64 factors, implicit) | Tín hiệu cộng tác user-item |
| Sequential | SASRec (self-attention, L=50) | Chuỗi hành vi gần nhất |
| Content | SBERT `all-MiniLM-L6-v2` (384d, frozen) | Ngữ nghĩa metadata sản phẩm (99,98% coverage) |
| Reranker (chốt) | Listwise MLP 3 nhánh (14 feature, 1.025 params) | Học kết hợp điểm ALS/SASRec/SBERT |

Baseline thêm: BPR-MF, SBERT-only, static blend, LightGBM reranker.

## 4. Kết quả (test, 1+100, 2.428.022 user)

| Model | HR@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| ALS | 0.6887 | 0.5351 | 0.4971 |
| SASRec | 0.7070 | 0.4900 | 0.4342 |
| BPR-MF | 0.7444 | 0.5403 | 0.4868 |
| SBERT | 0.4987 | 0.3022 | 0.2649 |
| Static z-score (ALS+SASRec) | 0.7222 | 0.5522 | 0.5090 |
| Listwise MLP 2 nhánh | 0.7661 | 0.5830 | 0.5348 |
| Listwise MLP + BPR | 0.7829 | 0.5987 | 0.5497 |
| **Listwise MLP + SBERT (chốt)** | **0.8009** | **0.6122** | **0.5618** |

Số liệu chi tiết: `docs/results/BAO_CAO_DATN.md`, `model_demo/model_config.json`.

## 5. Cấu trúc repo

```text
app/                  # FastAPI + frontend (demo)
Kaggle/               # dữ liệu prep, model, score, notebook
model_demo/           # config/model demo
scripts/              # script chạy demo
docs/                 # báo cáo, pipeline, kiến trúc
submission/           # gói nộp
```

## 6. Tải dữ liệu/artifact (file lớn)

| File | Mục đích | Nguồn |
|---|---|---|
| `sasrec/als/sbert_clean_test_scores_fp16.npy`, `listwise_mlp_3b_sbert.pt`, `prepped_Books_Electronics_m0.npz`, `sasrec_clean_test_cands_i32.npy`, `als_item_factors_aligned.npy`, `best_sasrec_...pt`, `listwise_mlp_10ep.pt` | Demo/rerank/realtime | Git LFS: https://github.com/TnClync/DATN (`git lfs pull`) |
| `app/artifacts_combined/item_metadata.db` (8,1 GB) | Ảnh/tên sản phẩm thật | [HF](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db) |
| `app/artifacts_combined/user_history.db` (358 MB) | Lịch sử user demo | [HF](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db) |
| `artifacts/sbert/sbert_item_embeddings_f16.npy` (682 MB) | Nhánh SBERT realtime | [HF](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy) |
| `New Data/` (~15 GB) | Dữ liệu đã xử lý để train | [HF](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data) |

Nguồn dữ liệu gốc: https://nijianmo.github.io/amazon/index.html. Kaggle tham khảo: [minhteonguyn/data-prep](https://www.kaggle.com/datasets/minhteonguyn/data-prep), [nguynteo/mateea](https://www.kaggle.com/datasets/nguynteo/mateea).

Tải nhanh metadata/SBERT:

```bash
pip install huggingface_hub
python - <<'PY'
from huggingface_hub import hf_hub_download
import os, shutil
repo = "Clync/datn-deep-hybrid-recommender-data"
for src, dst in [
    ("artifacts/item_metadata.db", "app/artifacts_combined/item_metadata.db"),
    ("artifacts/user_history.db", "app/artifacts_combined/user_history.db"),
    ("artifacts/sbert/sbert_item_embeddings_f16.npy", "artifacts/sbert/sbert_item_embeddings_f16.npy"),
]:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    p = hf_hub_download(repo_id=repo, filename=src, repo_type="dataset")
    shutil.copy(p, dst)
    print("ok", dst)
PY
```

## 7. Chạy demo

Yêu cầu: Python 3.10+, Git + Git LFS. (Frontend đã build sẵn `app/frontend/dist/`.)

```bash
git lfs install && git clone https://github.com/TnClync/DATN.git && cd DATN && git lfs pull
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000
```

(hoặc `cd app && uvicorn src.api.main:app --host 0.0.0.0 --port 8000`)

- Web UI: http://localhost:8000
- Offline (model chốt): http://localhost:8000/demo/clean?n=10&offset=0&model=3b
- CLI: `python scripts/demo_clean_rerank.py --n 10`

## 8. Ghi chú

- `/demo/clean` là demo offline trên điểm precompute 1+100; `/recommend` là realtime theo history nhập vào.
- Thiếu embedding SBERT đúng ánh xạ thì `/recommend` tự fallback 2 nhánh.
- Báo cáo chi tiết: `docs/results/BAO_CAO_DATN.md`.
