# Sổ tay quản lý Model, File & Pipeline (DATN)

Tài liệu này gom toàn bộ bản đồ **model nào · file nào dùng làm gì · lấy từ đâu · chạy code nào để ra** để bạn không bị rối giữa `Kaggle/`, `check/`, `artifacts/`, `model_demo/`.

> **Nguyên tắc an toàn:** Không di chuyển file gốc để tránh làm hỏng đường dẫn trong `app/`, `scripts/` và Git LFS. Thay vào đó, thư mục [Kaggle/INDEX_BY_MODEL/](file:///home/clyde/DATN/Kaggle/INDEX_BY_MODEL/) chứa các **shortcut (symlink)** gom file theo từng model để bạn mở xem trực quan (0 MB tốn thêm).

---

## 1. Sơ đồ pipeline tổng thể

```mermaid
flowchart LR
  A["Amazon 2018<br/>Books + Electronics (5-core)"] --> B["01_data_prep<br/>mapping(4).ipynb<br/>prepped_Books_Electronics_m0.npz"]
  B --> C["02_als (implicit CPU)<br/>train-als-datn-combined(4).ipynb<br/>HR@10 0.6887 / NDCG@10 0.5351"]
  B --> D["03_sasrec (1-head)<br/>als-sasrec(4).ipynb<br/>HR@10 0.7070 / NDCG@10 0.4900"]
  B --> E["04_bpr (BPR-MF)<br/>train-bpr-datn-combined(1).ipynb<br/>HR@10 0.7444 / NDCG@10 0.5403"]
  B --> F["05_sbert (all-MiniLM-L6-v2)<br/>sbert-clean-930k-eval.ipynb<br/>HR@10 0.4987 / NDCG@10 0.3022"]
  C --> G["06_rerank_2branch<br/>clean-rerank-2gpu-als-sasrec.ipynb<br/>HR@10 0.7661 / NDCG@10 0.5830"]
  D --> G
  C --> H["07_hybrid_bpr_3branch<br/>train_hybrid_bpr_clean_kaggle.py<br/>HR@10 0.7829 / NDCG@10 0.5987"]
  D --> H
  E --> H
  C --> I["08_final_3branch_sbert (MODEL CHỐT)<br/>sbert-fusion-suite-clean.ipynb<br/>HR@10 0.8009 / NDCG@10 0.6122"]
  D --> I
  F --> I
  I --> J["09_demo_realtime<br/>app/ (offline + realtime demo)"]
  G --> J
```

---

## 2. Bảng tóm tắt kết quả sạch (Test, N = 2.428.022, 1+100 seed 2027)

| Nhóm | Model | Hit@10 | NDCG@10 | MRR | File bằng chứng (JSON) |
|---|---|---:|---:|---:|---|
| Base CF | `ALS_implicit_cpu_aligned` | 0.6887 | 0.5351 | 0.4971 | [clean_model_verification.json](file:///home/clyde/DATN/Kaggle/outputs/clean_model_verification.json) |
| Base Seq | `SASRec_1head` | 0.7070 | 0.4900 | 0.4342 | [fusion_clean_report.json](file:///home/clyde/DATN/Kaggle/outputs/fusion_clean_report.json) |
| Base CF | `BPR-MF` (clean, best ep 5) | 0.7444 | 0.5403 | 0.4868 | [bpr_clean_local_test.json](file:///home/clyde/DATN/Kaggle/bpr/bpr_clean_local_test.json) |
| Base Content | `SBERT` (`all-MiniLM-L6-v2`, 384d) | 0.4987 | 0.3022 | 0.2649 | [sbert_clean_report.json](file:///home/clyde/DATN/check/sbert_clean_report.json) |
| Fusion 2 nhánh | `listwise_mlp_10ep_clean` (ALS+SASRec) | 0.7661 | 0.5830 | 0.5348 | [ci95_clean_models.json](file:///home/clyde/DATN/Kaggle/outputs/ci95_clean_models.json) |
| Fusion 2 nhánh | `lgbm_reranker_clean` (ALS+SASRec) | 0.7662 | 0.5823 | 0.5340 | [ci95_clean_models.json](file:///home/clyde/DATN/Kaggle/outputs/ci95_clean_models.json) |
| Fusion +BPR | `listwise_mlp_bpr_10ep_200kval` | 0.7829 | 0.5987 | 0.5497 | [hybrid_bpr_clean_200kval_report.json](file:///home/clyde/DATN/Kaggle/outputs/hybrid_bpr_clean_200kval_report.json) |
| **Fusion 3 nhánh (CHỐT)** | **`listwise_mlp_3b_sbert`** (ALS+SASRec+SBERT, 14 feat, 1.025 params) | **0.8009** | **0.6122** | **0.5618** | [sbert_fusion_suite_report.json](file:///home/clyde/DATN/Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json) |
| Fusion 3 nhánh (biến thể) | `inblock_gated_3b_sbert` | 0.8011 | 0.6122 | 0.5618 | [sbert_fusion_suite_report.json](file:///home/clyde/DATN/Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json) |

---

## 3. Chi tiết từng thành phần (File nào · Dùng làm gì · Lấy từ đâu · Chạy sao)

### `01_data_prep` — Dữ liệu, ánh xạ ID & tập ứng viên 1+100
* **Lấy từ đâu:** Amazon Review 2018 (Books + Electronics, 5-core) → Kaggle dataset `minhteonguyn/data-prep`, `nguynteo/mateea` (metadata text).
* **Notebook tạo ra:** [mapping(4).ipynb](file:///home/clyde/DATN/Kaggle/notebooks/preprocessing/mapping(4).ipynb) (`nguynteo/mapping`), [extract_item_metadata.ipynb](file:///home/clyde/DATN/Kaggle/notebooks/preprocessing/extract_item_metadata.ipynb).
* **File chính & mục đích:**
  * `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` (110 MB) — split leave-last-out & ánh xạ ID chuẩn (`1..930.677`).
  * `Kaggle/outputs/sasrec_clean_val_cands_i32.npy` & `sasrec_clean_test_cands_i32.npy` (936 MB × 2) — ma trận ứng viên 1+100 dùng chung cho mọi model sạch.
  * `Kaggle/outputs/sasrec_clean_test_gts_i32.npy` (9.3 MB) — ground truth cột 0 của tập test.
  * `app/artifacts_combined/item_metadata.db` (920 MB) — thông tin tên/ảnh/brand/category cho UI demo.
  * `app/artifacts_combined/user_history.db` (343 MB) — lịch sử user cho demo realtime.

### `02_als` — Collaborative Filtering (ALS, implicit CPU, 64 chiều)
* **Lấy từ đâu:** Kaggle `minhteonguyn/train-als-datn-combined` & `minhteonguyn/als-sasrec`.
* **Notebook:** [train-als-datn-combined(4).ipynb](file:///home/clyde/DATN/Kaggle/notebooks/minhteonguyn/train-als-datn-combined(4).ipynb).
* **File chính & mục đích:**
  * `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy` (228 MB) — **dùng cho `/recommend` realtime**.
  * `Kaggle/models/als_implicit_cpu/als_user_factors_aligned.npy` (593 MB) — vector user để chấm offline.
  * `Kaggle/outputs/als_clean_val_scores_fp16.npy` & `als_clean_test_scores_fp16.npy` (468 MB × 2) — điểm ALS precompute cho rerank & `/demo/clean`.
  * Log & metric: `check/minhteonguyn__train-als-datn-combined/train-als-datn-combined.log`, `Kaggle/models/als_implicit_cpu/als_implicit_cpu_metrics.json`.

### `03_sasrec` — Sequential Recommendation (SASRec 1-head)
* **Lấy từ đâu:** Kaggle `minhteonguyn/als-sasrec` (bản model lưu trữ trên `nguynteo/sact`).
* **Notebook / Script:** [als-sasrec(4).ipynb](file:///home/clyde/DATN/Kaggle/notebooks/minhteonguyn/als-sasrec(4).ipynb), [score_sasrec_clean.py](file:///home/clyde/DATN/Kaggle/outputs/score_sasrec_clean.py).
* **File chính & mục đích:**
  * `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt` (683 MB) — checkpoint đầy đủ **dùng cho `/recommend` realtime**.
  * `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100.pt` (228 MB) — trọng số rút gọn (inference/eval).
  * `Kaggle/outputs/sasrec_clean_val_scores_fp16.npy` & `sasrec_clean_test_scores_fp16.npy` (468 MB × 2) — điểm SASRec precompute cho rerank & `/demo/clean`.
  * Lịch sử train: `Kaggle/outputs/sasrec_Books_Electronics_1plus100_history.csv` (epoch 1→8).

### `04_bpr` — Collaborative Filtering (BPR-MF)
* **Lấy từ đâu:** Kaggle `nguynteo/bpr-clean-benchmark` & notebook `train-bpr-datn-combined(1).ipynb`.
* **Notebook / Script:** [train-bpr-datn-combined(1).ipynb](file:///home/clyde/DATN/Kaggle/notebooks/nguynteo/train-bpr-datn-combined(1).ipynb), [bpr-clean-benchmark.py](file:///home/clyde/DATN/Kaggle/notebooks/nguynteo/bpr-clean-benchmark.py).
* **File chính & mục đích:**
  * `Kaggle/bpr/bpr_best_Books+Electronics.pt` (860 MB) — checkpoint BPR gốc.
  * `Kaggle/bpr/bpr_clean_compat.pt` & `bpr_clean_val_compat.pt` (824 MB × 2) — bản retrain khớp ID chuẩn `data-prep`.
  * `Kaggle/outputs/bpr_clean_val_scores_fp16.npy` & `bpr_clean_test_scores_fp16.npy` (468 MB × 2) — điểm BPR precompute.
  * Metric & log: `Kaggle/bpr/bpr_clean_local_test.json` (**số báo cáo chính**: HR@10 `0.7444` / NDCG@10 `0.5403`, `SparseAdam lr=0.005`, `batch=131072`, `best_epoch=5`, loss hội tụ `0.1064`), `Kaggle/bpr/bpr_clean_val_local.json` (history ep 1→5).
  * *Lưu ý phân biệt:* `Kaggle/bpr/bpr_clean_benchmark.json` (HR@10 `0.5412`, `bpr-clean-benchmark.log`) là **lần thử Kaggle dùng dense optimizer `lr=1e-3, weight_decay=1e-4` nên bị kẹt/chưa hội tụ (loss `0.6625`)**, **không dùng làm số báo cáo chính**.

### `05_sbert` — Content-based (`all-MiniLM-L6-v2`, 384d, coverage 99.98%)
* **Lấy từ đâu:** Kaggle `minhteonguyn/sbert-clean-930k-eval` & `nguynteo/sbert-clean-930k-eval` (input: `nguynteo/mateea` + `minhteonguyn/data-prep`).
* **Notebook / Script:** [sbert-clean-930k-eval.ipynb](file:///home/clyde/DATN/Kaggle/notebooks/minhteonguyn/sbert-clean-930k-eval.ipynb), [sbert_clean_930k.py](file:///home/clyde/DATN/Kaggle/notebooks/nguynteo/sbert_clean_930k.py).
* **File chính & mục đích:**
  * `artifacts/sbert/sbert_item_embeddings_f16.npy` (682 MB) — **embedding item dùng cho `/recommend` realtime nhánh SBERT**.
  * `Kaggle/models/fusion_sbert_rerank/sbert_val_scores_fp16.npy` & `sbert_test_scores_fp16.npy` (468 MB × 2) — điểm SBERT precompute cho rerank & `/demo/clean`.
  * Metric & log: `check/sbert_clean_report.json`, `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json`, `Kaggle/outputs/sbert_clean/sbert-clean-930k-eval-nguynteo.log`.

### `06_rerank_2branch` — Fusion 2 nhánh (ALS + SASRec, 9 đặc trưng)
* **Lấy từ đâu:** Kaggle `minhteonguyn/clean-rerank-2gpu-als-sasrec` + script local.
* **Notebook / Script:** [clean-rerank-2gpu-als-sasrec.ipynb](file:///home/clyde/DATN/Kaggle/notebooks/minhteonguyn/clean-rerank-2gpu-als-sasrec.ipynb), [fusion_clean.py](file:///home/clyde/DATN/Kaggle/outputs/fusion_clean.py), [train_rerankers_clean.py](file:///home/clyde/DATN/Kaggle/outputs/train_rerankers_clean.py).
* **File chính & mục đích:**
  * `Kaggle/outputs/listwise_mlp_10ep_clean.pt` (5.5 KB) — **fallback realtime** (copy sang `model_demo/listwise_mlp_10ep.pt`).
  * `Kaggle/outputs/early_mlp_clean_state.pt` (3.7 KB) — Early MLP 2 nhánh (ablation).
  * `Kaggle/outputs/lgbm_reranker_clean.txt` (428 KB) — LightGBM reranker 2 nhánh.
  * Log & metric: `Kaggle/outputs/clean_rerank_2gpu_als_sasrec.log`, `Kaggle/outputs/ci95_clean_models.json`, `Kaggle/outputs/kaggle_v5_clean_rerank_report.json`.

### `07_hybrid_bpr_3branch` — Ablation +BPR (ALS + SASRec + BPR, 12 đặc trưng, 200k val)
* **Script tạo ra:** [train_hybrid_bpr_clean_kaggle.py](file:///home/clyde/DATN/Kaggle/outputs/train_hybrid_bpr_clean_kaggle.py) / [train_hybrid_bpr_clean.py](file:///home/clyde/DATN/Kaggle/outputs/train_hybrid_bpr_clean.py).
* **File chính:** `listwise_mlp_bpr_10ep_200kval.pt`, `early_mlp_bpr_5ep_200kval.pt`, `hybrid_bpr_clean_200kval_report.json`, `early_mlp_bpr_clean_200kval_report.json`.

### `08_final_3branch_sbert` — **Model chốt 3 nhánh (ALS + SASRec + SBERT, 14 đặc trưng, 500k val)**
* **Lấy từ đâu:** Kaggle `minhteonguyn/sbert-fusion-suite-clean`.
* **Notebook:** [sbert-fusion-suite-clean.ipynb](file:///home/clyde/DATN/Kaggle/notebooks/minhteonguyn/sbert-fusion-suite-clean.ipynb).
* **File chính & mục đích:**
  * **`Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`** (6.7 KB) — **trọng số model chốt** (HR@10 `0.8009` / NDCG@10 `0.6122`).
  * `early_mlp_3b_sbert.pt`, `inblock_gated_3b_sbert.pt`, `listwise_mlp_2b.pt`, `early_mlp_2b.pt` — các biến thể so sánh công bằng cùng tập ứng viên.
  * Báo cáo & CI95: `Kaggle/outputs/sbert_fusion_suite/sbert_fusion_suite_report.json`.

### `09_demo_realtime` — Chạy Web App Demo
* **Thư mục:** `app/`, `model_demo/` ([model_config.json](file:///home/clyde/DATN/model_demo/model_config.json)).
* **Offline demo (`/demo/clean`):** dùng `listwise_mlp_3b_sbert.pt` + 3 file `*_test_scores_fp16.npy` (ALS, SASRec, SBERT) + `prepped_Books_Electronics_m0.npz`.
* **Realtime demo (`/recommend`):** dùng `als_item_factors_aligned.npy` + `best_sasrec_Books_Electronics_1plus100_full.pt` + `sbert_item_embeddings_f16.npy` + `listwise_mlp_10ep.pt` (fallback 2 nhánh) + `item_metadata.db` + `user_history.db`.

---

## 4. Cách chạy lại từng bước (tóm tắt)

```bash
# 1) Chạy app demo (nếu đã đủ artifact như hiện tại)
# Xem hướng dẫn đầy đủ trong README.md

# 2) Tái lập chấm sạch SASRec & verify
python Kaggle/outputs/score_sasrec_clean.py
python Kaggle/outputs/verify_clean.py

# 3) Tái lập rerank 2 nhánh (ALS + SASRec) từ precompute scores
python Kaggle/outputs/fusion_clean.py
python Kaggle/outputs/train_rerankers_clean.py

# 4) Tái lập ablation 3 nhánh (+BPR, 200k val)
python Kaggle/outputs/train_hybrid_bpr_clean.py

# 5) Các bước GPU nặng (train ALS, SASRec, BPR, encode SBERT 930k, Fusion Suite 3 nhánh)
# Mở đúng notebook trong Kaggle/notebooks/minhteonguyn/ hoặc nguynteo/ và chạy trên Kaggle GPU T4x2.
```

---

## 5. Phân biệt thư mục cũ/tham khảo (có thể bỏ qua khi đọc báo cáo)

* `check/` — thư mục tạm khi tải/đối chiếu output từ Kaggle (bản chính đã nằm ở `Kaggle/outputs/`, `Kaggle/models/`, `artifacts/`).
* `Kaggle/samplemodel/` & `Kaggle/models/eval_all_models_unified/` — các thử nghiệm/ablation cũ (có một số file leak cũ như `sasrec_recheck`, **không dùng số trong đây làm kết luận chính**).
* `Kaggle/INDEX_BY_MODEL/` — thư mục shortcut (symlink) gom theo 9 bước ở trên để mở xem nhanh.
