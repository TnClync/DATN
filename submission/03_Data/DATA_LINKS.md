# Nguồn tải dữ liệu (đầy đủ trong `README.md` mục 2)

## 1) Artifact chạy demo qua Git LFS (~16 GB)

Nguồn: https://github.com/TnClync/DATN

```bash
git lfs install
git lfs pull
git lfs ls-files --size | head
```

Gồm: `Kaggle/outputs/{sasrec,als}_clean_test_scores_fp16.npy`, `Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy`, `Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt`, `Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz`, `Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy`, `Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt`, `model_demo/listwise_mlp_10ep.pt`.

## 2) Metadata + SBERT embedding từ Hugging Face

- [item_metadata.db (8,1 GB, bắt buộc để có ảnh/tên thật)](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db) → chép vào `app/artifacts_combined/item_metadata.db`
- [user_history.db (358 MB, tuỳ chọn)](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db) → `app/artifacts_combined/user_history.db`
- [sbert_item_embeddings_f16.npy (1,76 GB, để `/recommend` chạy 3 nhánh realtime)](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy) → `artifacts/sbert/sbert_item_embeddings_f16.npy`
- [Danh sách đầy đủ artifacts](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/artifacts)

Có thể tải tự động bằng snippet `hf_hub_download` trong `README.md` mục 2.2.

## 3) Dữ liệu gốc / dữ liệu huấn luyện (không cần cho demo)

- Nguồn gốc Amazon Review Data (2018), Ni et al.: https://nijianmo.github.io/amazon/index.html (chọn category *Books* và *Electronics*, bản 5-core).
- `New Data/` (dữ liệu đã xử lý dùng để train, ~15 GB): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data
- Dữ liệu tham khảo trên Kaggle: [minhteonguyn/data-prep](https://www.kaggle.com/datasets/minhteonguyn/data-prep) (0,55 GB), [nguynteo/mateea](https://www.kaggle.com/datasets/nguynteo/mateea) (metadata).

```bash
kaggle datasets download -d minhteonguyn/data-prep -p "New Data" --unzip
kaggle datasets download -d nguynteo/mateea -p "New Data" --unzip
```
