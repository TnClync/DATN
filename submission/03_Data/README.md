# `03_Data/` — Toàn bộ dữ liệu & code xử lý dữ liệu

> Các thư mục `processed/`, `prepped/`, `demo_db/`, `code/` dùng **symlink** trỏ về file gốc (0 MB tốn thêm, không làm hỏng đường dẫn trong `app/` hay Git LFS). Khi cần copy/zip thật để nộp Drive, dùng `cp -rL`.

| Mục | Chứa gì? |
|---|---|
| `processed/` | `Interactions_5core`, `Metadata`, `5core_prepped` (211/211 file khớp Hugging Face), `dataset_statistics.json`, `kcore_history.json` |
| `prepped/` | `prepped_Books_Electronics_m0.npz`, ma trận ứng viên 1+100 (`sasrec_clean_*_cands_i32.npy`, `test_gts_i32.npy`) |
| `demo_db/` | `item_metadata.db` (930.677 item), `user_history.db` (19.153.137 dòng) |
| `code/` | `mapping(4).ipynb`, `meta-review.ipynb`, `extract_item_metadata.ipynb`, `sbert_clean_930k.py`, `score_sasrec_clean.py`, `verify_clean.py`, `download_demo_data.py`, `demo_clean_rerank.py` |
| `DATA_LINKS.md` | Danh sách link tải gốc (GitHub LFS, Hugging Face, Kaggle) |
| `demo_products.json` | Dữ liệu sản phẩm mẫu cho giao diện demo |
