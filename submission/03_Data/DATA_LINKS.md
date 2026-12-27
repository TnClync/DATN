# Nguồn tải dữ liệu và mục đích từng bộ (đầy đủ trong `README.md` mục 2)

## 1) Artifact chạy demo (Git LFS, ~6 GB)

Nguồn: https://github.com/TnClync/DATN (`git lfs pull`).

| File | Mục đích |
|---|---|
| `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy` | Điểm SASRec precompute cho `/demo/clean` (ma trận 1+100). |
| `Kaggle/outputs/als_clean_test_scores_fp16.npy` | Điểm ALS precompute cho `/demo/clean` (ma trận 1+100). |
| `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy` | Điểm SBERT precompute cho `/demo/clean` nhánh 3 (1+100). Bản gốc: https://www.kaggle.com/datasets/minhteonguyn/sbertclean-eval. |
| `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt` | Trọng số model chốt 3 nhánh (ALS+SASRec+SBERT, 14 feat) cho offline demo. |
| `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz` | Dữ liệu đã prep (split/ánh xạ/candidate matrix) dùng cho demo và đánh giá. |
| `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy` | ALS item factors để `/recommend` realtime tính điểm ALS. |
| `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt` | Checkpoint SASRec để `/recommend` realtime tính điểm SASRec. |
| `model_demo/listwise_mlp_10ep.pt` | Trọng số reranker 2 nhánh (fallback realtime khi thiếu SBERT embedding). |

## 2) Metadata + SBERT embedding (Hugging Face)

| File | Mục đích | Link |
|---|---|---|
| `app/artifacts_combined/item_metadata.db` (8,1 GB) | Hiển thị ảnh/tên/brand/category thật cho sản phẩm trong UI/API. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db |
| `app/artifacts_combined/user_history.db` (358 MB, tuỳ chọn) | Lịch sử user demo/login để gợi ý realtime có ngữ cảnh. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db |
| `artifacts/sbert/sbert_item_embeddings_f16.npy` (682 MB) | Embedding SBERT item (930,677 item, 384d) để `/recommend` tính điểm nhánh SBERT realtime. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy |
| `artifacts/sbert_fusion_suite/*` | Bộ model/biến thể SBERT fusion (listwise/early_mlp/inblock) + report. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/artifacts/sbert_fusion_suite |

Danh sách đầy đủ: https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/artifacts

## 3) Dữ liệu gốc / huấn luyện (không cần cho demo)

| Bộ dữ liệu | Mục đích | Link |
|---|---|---|
| Amazon Review Data (2018) — Books, Electronics (5-core) | Nguồn gốc thô để dựng lại pipeline (review/metadata gốc). | https://nijianmo.github.io/amazon/index.html |
| `New Data/5core_prepped/` (~0,55 GB, đã xử lý) | **Tập train/val/test** dùng để train và đánh giá. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data/5core_prepped |
| `New Data/Interactions_5core/` (đã xử lý) | 37.356.341 tương tác sau lọc 5-core hai chiều, trước khi chia tập. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data/Interactions_5core |
| `New Data/Metadata/` (~15 GB, dữ liệu gốc) | Mô tả sản phẩm Books và Electronics, nguồn của nhánh SBERT. | https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data/Metadata |
| `minhteonguyn/data-prep` (Kaggle, 0,55 GB) | Ánh xạ `item_idx` 1..930.677 và split chuẩn dùng trong thí nghiệm. | https://www.kaggle.com/datasets/minhteonguyn/data-prep |
| `nguynteo/mateea` (Kaggle) | Metadata sản phẩm (`combined_cb_prep/meta_text.parquet`) phục vụ nhánh SBERT/content. | https://www.kaggle.com/datasets/nguynteo/mateea |
| `minhteonguyn/sbertclean-eval` (Kaggle) | SBERT clean eval output (embedding/score 930,677 item) để tái lập/đối chiếu nhánh SBERT. | https://www.kaggle.com/datasets/minhteonguyn/sbertclean-eval |
| `nguynteo/sact` (Kaggle model) | Model SBERT/SACT dùng trong kernel SBERT clean. | https://www.kaggle.com/models/nguynteo/sact |

### Kernel/output liên quan (nếu cần tái lập)

| Nguồn | Mục đích | File trong repo |
|---|---|---|
| `minhteonguyn/clean-rerank-2gpu-als-sasrec` (Kaggle kernel) | Bộ output clean rerank (`als/sasrec_*_scores_fp16.npy`, `early_mlp_clean.pt`, `listwise_mlp_clean.pt`, `report_clean_rerank.json`, `test/val_cands_i32.npy`) | `Kaggle/notebooks/minhteonguyn/clean-rerank-2gpu-als-sasrec.ipynb` |
| `minhteonguyn/sbert-clean-930k-eval` (Kaggle kernel) | Tạo embedding/score SBERT clean 930k | `Kaggle/notebooks/minhteonguyn/sbert-clean-930k-eval.ipynb` |

```bash
kaggle datasets download -d minhteonguyn/data-prep -p "New Data" --unzip
kaggle datasets download -d nguynteo/mateea -p "New Data" --unzip
```
