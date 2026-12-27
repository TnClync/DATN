# Cấu trúc thư mục `Kaggle/`

> **Mở trước:** [INDEX_BY_MODEL/](file:///home/clyde/DATN/Kaggle/INDEX_BY_MODEL/) — đã gom shortcut theo 9 bước pipeline (`01_data_prep` → `09_demo_realtime`), dễ xem nhất.  
> Xem chi tiết từng model & kết quả: [MODEL_GUIDE.md](file:///home/clyde/DATN/MODEL_GUIDE.md).

## Thư mục chính (giữ nguyên đường dẫn cho `app/` & Git LFS)

| Thư mục | Chứa gì? |
|---|---|
| `INDEX_BY_MODEL/` | Shortcut (symlink) gom theo từng model (`01_` → `09_`) — **bắt đầu từ đây** |
| `notebooks/` | Toàn bộ `.ipynb`/`.py` phân theo `minhteonguyn/`, `nguynteo/`, `preprocessing/` ([README](file:///home/clyde/DATN/Kaggle/notebooks/README.md)) |
| `kernels/` | 4 thư mục push Kaggle CLI (`kernel-metadata.json` + `.ipynb`) |
| `cache_prepped/` | `prepped_Books_Electronics_m0.npz` (split & mapping chuẩn) |
| `outputs/` | Trọng số SASRec, score precompute sạch, rerankers (2 nhánh, +BPR, **model chốt +SBERT**), log & JSON báo cáo |
| `bpr/` | Checkpoint BPR-MF, score/metrics & `bpr_clean_benchmark.json` |
| `models/` | Factor ALS aligned, embedding/score SBERT & các thực nghiệm ablation cũ |

## Thư mục lưu trữ đối chiếu / cũ (không dùng số liệu làm kết luận chính)

| Thư mục | Chứa gì? |
|---|---|
| `audit_als_sasrec/` | JSON audit ALS & SASRec |
| `clean_eval_v1/` | JSON kiểm tra chống leak |
| `samplemodel/` | Output của kernel cũ `minhteonguyn/notebookd8843132fb` |
