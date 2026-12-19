# Phân chia dữ liệu: 5-core Leave-Last-Out

## 1. Nguồn dữ liệu

- **Dataset:** `nguynteo/5to5itemtouser` (`Interactions_5core`), bản local: `New Data/Interactions_5core/` (200 parquet part, ~0.404 GB).
- **Schema (6 cột, không null):** `item_key` (string, `domain::asin`), `reviewerID` (string), `asin` (string), `rating` (double), `unixReviewTime` (int64), `domain` (string).
- **Quy mô gốc (sau 5-core):** 37,356,341 tương tác · 2,807,579 user · 930,940 item (distinct toàn cục) · 1996-05-20 → 2018-10-04.

| domain | rows | users (distinct) | items (distinct) |
|---|---:|---:|---:|
| Books | 28,823,833 | 2,487,079 | 743,657 |
| Electronics | 8,532,508 | 1,645,699 | 187,283 |

*Tổng user/item theo domain > distinct toàn cục vì có user/item xuất hiện ở cả 2 domain.*

## 2. Quy tắc tiền xử lý

| Bước | Quy tắc |
|---|---|
| Positive | **Không lọc rating** (`rating_filter: null`) — mọi tương tác 5-core là tín hiệu ngầm (implicit feedback) |
| Dedup | 1 dòng / (user, item), giữ lần tương tác **mới nhất** |
| 5-core | Lặp đến hội tụ: chỉ giữ user và item có >= 5 hành động |
| Thứ tự | Sắp theo `unixReviewTime` (tie-break ổn định) trong từng user |

> `Interactions_5core` đã là bộ 5-core; notebook prep hiện tại (`kaggle/datn-5core-prep/prep.ipynb`) chỉ **sort + leave-last-out** theo từng domain, giả định dữ liệu đã lọc sẵn.

## 3. Phân chia (Leave-Last-Out per user)

Chia **theo từng user** (không chia theo mốc thời gian toàn cục). Với chuỗi hành động của user `u` sắp theo thời gian `S^u = (i1, ..., i_{n-1}, i_n)`:

- **Train** = `i1 ... i_{n-2}` (phần còn lại)
- **Validation** = `i_{n-1}` (gần nhì)
- **Test** = `i_n` (gần nhất)

Ví dụ: user có 6 tương tác `i1..i6` → train=`i1..i4`, val=`i5`, test=`i6`.

Ràng buộc: user phải có đủ lịch sử để tách (>= 3 sau lọc); số đếm split cụ thể ghi trong `split_metadata.json` sau khi chạy prep.

## 4. Sơ đồ

```
Mỗi user (đã sort theo unixReviewTime)
┌──────────────────────────────────┬──────────┬──────────┐
│            TRAIN                 │   VAL    │   TEST   │
│        i1 ... i_{n-2}            │  i_{n-1} │   i_n    │
│  (học pattern / build history)   │ (tune)   │ (đánh giá)│
└──────────────────────────────────┴──────────┴──────────┘
                                   gần nhì     gần nhất
```

## 5. Chống rò rỉ & đánh giá

- **Rò rỉ:** 0 item val và 0 item test xuất hiện trong train (kiểm tra theo `split_metadata.json`).
- **Validation:** chọn checkpoint/trọng số theo **NDCG@10** trên validation (tie-break HR@10).
- **Test:** chấm **một lần** trên test split.

Hai protocol đánh giá đang dùng trong repo (chọn theo kernel, ghi rõ khi báo kết quả):

| Protocol | Cách chấm | Dùng ở |
|---|---|---|
| **Full-catalog** (chuẩn 5-core repo) | Xếp hạng trên toàn catalog; ẩn toàn bộ lịch sử `train+val+test`; rank = số item ngoài lịch sử có score > score(positive) | `datn5core_cf/lightgcn/hagr/earlyfusionv3/latefusionv3` |
| **Sampled 1+100** (kiểu SASRec paper) | 1 ground-truth + 100 negative ngẫu nhiên (không nằm trong lịch sử user) | `kaggle/train_sasrec/train_sasrec.ipynb` |

## 6. Layout dữ liệu sau prep

Prep notebook: `kaggle/datn-5core-prep/prep.ipynb` (chạy 1 lần, tách 2 domain).

```
artifacts/5core_prepped/
  Books.parquet            # 1 file/domain, có cột split=train/val/test
  Electronics.parquet
  split_metadata.json      # counts, leakage checks
```

Mỗi parquet gồm: `user_idx, item_idx, unixReviewTime, rating, reviewerID, asin, item_key, domain, split`.
`user_idx` đánh số riêng trong từng domain.

Format cũ (kernel 5-core) cũng được hỗ trợ:
```
<prep_base>/data/{train,validation,test}/part-00000.parquet + split_metadata.json
```

## 7. Kết quả prep thực tế (đã chạy)

Nguồn: `New Data/5core_prepped/5core_prepped/split_metadata.json` (prep trên Kaggle, `sasrec_5core_leave_one_out`, có lọc lại 5-core trong từng domain).

Layout thực tế:
```
New Data/5core_prepped/5core_prepped/
  Books/{train,val,test}.parquet
  Electronics/{train,val,test}.parquet
  split_metadata.json
```

| Domain | users | items | train rows | val rows | test rows | total rows |
|---|---:|---:|---:|---:|---:|---:|
| Books | 1,863,213 | 743,625 | 23,507,254 | 1,863,213 | 1,863,213 | 27,233,680 |
| Electronics | 712,697 | 187,052 | 5,141,198 | 712,697 | 712,697 | 6,566,592 |

Chi tiết theo split:

| Domain | split | rows | users | items |
|---|---|---:|---:|---:|
| Books | train | 23,507,254 | 1,863,213 | 741,324 |
| Books | val | 1,863,213 | 1,863,213 | 423,894 |
| Books | test | 1,863,213 | 1,863,213 | 404,778 |
| Electronics | train | 5,141,198 | 712,697 | 185,370 |
| Electronics | val | 712,697 | 712,697 | 118,902 |
| Electronics | test | 712,697 | 712,697 | 110,110 |

## 8. Dữ liệu cho từng model

| Model | Train | Eval |
|---|---|---|
| Popularity / ALS / BPR | `data/train` | `data/validation`, `data/test` |
| LightGCN | graph từ `data/train` (undirected bipartite) | val/test |
| HAGR (LightGCN + SASRec + gate) | graph + chuỗi từ `data/train` | val/test |
| SASRec (standalone notebook) | đọc trực tiếp `Interactions_5core` raw, tự split | val/test (sampled 1+100) |
| Early/Late Fusion V3 | `data/train` + factor/embedding đã train | val/test |
