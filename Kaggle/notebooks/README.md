# Notebooks

Sắp xếp theo mục đích/tài khoản nguồn.

- `preprocessing/` — xử lý dữ liệu / mapping / metadata
  - `mapping(4).ipynb` — mapping `item_idx`, chuẩn bị/split dữ liệu
  - `extract_item_metadata.ipynb` — trích xuất metadata sản phẩm
- `minhteonguyn/` — notebook liên quan tài khoản Kaggle minhteonguyn
  - `als-sasrec(4).ipynb`
  - `train-als-datn-combined(4).ipynb`
  - `asaav.ipynb` (audit/eval)
  - `clean-rerank-2gpu-als-sasrec.ipynb` (chạy lại reranker 2 nhánh)
  - `sbert-clean-930k-eval.ipynb` (embedding và điểm SBERT của model chốt)
- `nguynteo/` — notebook liên quan tài khoản Kaggle nguynteo
  - `sbert_clean_930k.ipynb` (bản `.py`: `Kaggle/kernels/sbert_clean_930k/`)
  - `sbert_fusion_suite.ipynb`
  - `train-bpr-datn-combined(1).ipynb`

Ghi chú: tải thêm notebook từ Kaggle (khi đã có auth):
```bash
kaggle kernels list --user minhteonguyn
kaggle kernels list --user nguynteo
kaggle kernels pull <owner>/<kernel-slug> -p Kaggle/notebooks/<owner>/
```
