# Danh mục Notebooks & Kernels (Kaggle + Local)

Đã dọn các bản trùng (SHA256 giống nhau ở `Kaggle/*.ipynb` và `nguynteo/sbert_clean_930k.ipynb`), chuyển `sbert-fusion-suite-clean.ipynb` về đúng account nguồn `minhteonguyn/`, và gom đủ log/report liên quan.

## 1) `preprocessing/` — Tiền xử lý & metadata

| File local | Nguồn Kaggle | Vai trò | Log / Output liên quan |
|---|---|---|---|
| `preprocessing/mapping(4).ipynb` | `nguynteo/mapping` | Mapping `item_idx` (1..930.677), split leave-last-out | `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` |
| `preprocessing/extract_item_metadata.ipynb` | `nguynteo/extract-item-metadata-demo` (`minhteonguyn/extract-item-metadata-demo`) | Trích xuất metadata sản phẩm vào SQLite demo | `Kaggle/kernels/extract_item_metadata/extract-item-metadata-demo.log`, `app/artifacts_combined/item_metadata.db` |

## 2) `minhteonguyn/` — Account Kaggle `minhteonguyn`

| File local | Kaggle kernel slug | Vai trò / Kết quả chính | Log & Evidence JSON |
|---|---|---|---|
| `minhteonguyn/train-als-datn-combined(4).ipynb` | `minhteonguyn/train-als-datn-combined` | Train ALS (implicit CPU, 64d, iter 5→40) | `check/minhteonguyn__train-als-datn-combined/train-als-datn-combined.log`, `Kaggle/models/als_implicit_cpu/als_implicit_cpu_metrics.json` |
| `minhteonguyn/als-sasrec(4).ipynb` | `minhteonguyn/als-sasrec` | Train/eval ALS + SASRec (30/30 cell output) | `Kaggle/outputs/sasrec_Books_Electronics_1plus100_history.csv`, `Kaggle/outputs/clean_model_verification.json` |
| `minhteonguyn/asaav.ipynb` | Audit / eval phụ | Audit & kiểm tra chỉ số (8/8 cell output) | `Kaggle/audit_als_sasrec/audit_report.json` |
| `minhteonguyn/clean-rerank-2gpu-als-sasrec.ipynb` | `minhteonguyn/clean-rerank-2gpu-als-sasrec` | Chấm clean 1+100 (seed 2027) & rerank 2 nhánh (Listwise MLP HR@10 `0.7661` / NDCG@10 `0.5830`) | `Kaggle/outputs/clean_rerank_2gpu_als_sasrec.log`, `Kaggle/outputs/ci95_clean_models.json`, `check/clean_rerank_out/report_clean_rerank.json` |
| `minhteonguyn/sbert-clean-930k-eval.ipynb` | `minhteonguyn/sbert-clean-930k-eval` | Tạo embedding & score SBERT clean 930.488/930.677 item | `check/sbert_clean_report.json`, `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json` |
| `minhteonguyn/sbert-fusion-suite-clean.ipynb` | `minhteonguyn/sbert-fusion-suite-clean` | **Model chốt 3 nhánh +SBERT** (`listwise_mlp_3b_sbert`: HR@10 **`0.8009`** / NDCG@10 **`0.6122`**) | `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`, `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt` |

## 3) `nguynteo/` — Account Kaggle `nguynteo`

| File local | Kaggle kernel slug | Vai trò / Kết quả chính | Log & Evidence JSON |
|---|---|---|---|
| `nguynteo/train-bpr-datn-combined(1).ipynb` | BPR-MF gốc | Train BPR-MF trên combined dataset | `Kaggle/bpr/bpr_metrics_all.json`, `Kaggle/bpr/bpr_clean_val_local.json`, `Kaggle/bpr/bpr_clean_local_test.json` |
| `nguynteo/bpr-clean-benchmark.py` | `nguynteo/bpr-clean-benchmark` | Benchmark BPR-MF retrain sạch trên 1+100 (10 epoch) | `Kaggle/bpr/bpr-clean-benchmark.log`, `Kaggle/bpr/bpr_clean_benchmark.json` |
| `nguynteo/sbert-clean-930k-eval.ipynb` (+ `sbert_clean_930k.py`) | `nguynteo/sbert-clean-930k-eval` | Bản encode SBERT clean 930k trên `nguynteo` | `Kaggle/outputs/sbert_clean/sbert-clean-930k-eval-nguynteo.log`, `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json` |

## 4) Ghi chú xác thực Kaggle API

* Trên máy, `~/.kaggle/kaggle.json` trả về `401 Unauthorized`, nhưng **`~/.kaggle/access_token` hoạt động tốt với header `Authorization: Bearer <token>`** cho cả `minhteonguyn` và `nguynteo`.
* Hai notebook `sbert-clean-930k-eval` và `sbert-fusion-suite-clean` trên Kaggle được chạy qua API nên bản `.ipynb` trên server cũng không lưu cell output; kết quả và trọng số chính nằm trong các file `.json` / `.pt` / `.npy` tương ứng ở bảng trên.
