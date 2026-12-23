# Sơ đồ xử lý dữ liệu — Amazon Books + Electronics

```mermaid
flowchart TD
    A["TRƯỚC XỬ LÝ — raw<br/>71,737,662 dòng · 6 cột<br/><br/>1. item_key = domain::asin<br/>2. reviewerID<br/>3. asin<br/>4. rating<br/>5. unixReviewTime<br/>6. domain"] --> B

    B["LƯỢT 1 — gộp Books + Electronics<br/>• dedup theo (user, item), giữ lần mới nhất<br/>• 5-core 2 chiều toàn cục: user ≥ 5, item ≥ 5, lặp đến hội tụ"] --> C

    C["SAU 5-CORE TOÀN CỤC<br/>37,356,341 dòng · vẫn 6 cột<br/>2,807,579 user · 930,940 item"] --> D

    D["LƯỢT 2 — 5-core riêng từng domain<br/>user ≥ 5, item ≥ 5; sắp xếp theo unixReviewTime;<br/>leave-one-out + cột split"] --> E

    E["SAU CHIA SPLIT<br/>33,800,272 dòng · 7 cột<br/>= 6 cột gốc + split · 930,677 item"]

    E --> T["TRAIN<br/>28,648,452 dòng · 84.8%<br/>i1 … i(n-2)"]
    E --> V["VAL<br/>2,575,910 dòng · 7.6%<br/>i(n-1)"]
    E --> TE["TEST<br/>2,575,910 dòng · 7.6%<br/>i_n"]
```

Chia theo **từng user** (không phải mốc thời gian toàn cục): sau khi sort, hai tương tác cuối là validation và test, phần còn lại là train. Ảnh dùng cho báo cáo: `docs/assets/data_pipeline.png`.

## 1. Schema trước xử lý

| # | Cột | Kiểu | Ý nghĩa |
|---:|---|---|---|
| 1 | `item_key` | string | Khóa sản phẩm, dạng `domain::asin` |
| 2 | `reviewerID` | string | Mã người dùng Amazon |
| 3 | `asin` | string | Mã sản phẩm Amazon |
| 4 | `rating` | double | Điểm đánh giá; không dùng để lọc tín hiệu |
| 5 | `unixReviewTime` | int64 | Thời gian đánh giá, dùng để sắp xếp |
| 6 | `domain` | string | `Books` hoặc `Electronics` |

Tổng: **71,737,662 dòng · 6 cột**. Mọi tương tác được xem là phản hồi ngầm; không lọc theo `rating`.

## 2. Schema sau xử lý

Sau lượt 1 (5-core toàn cục) vẫn giữ nguyên 6 cột ở trên: **37,356,341 dòng**, 2,807,579 user, 930,940 item. Lượt 2 áp 5-core riêng cho từng domain trước leave-one-out, làm dòng giảm còn 33,800,272 và item còn 930,677.

Sau bước chia split, file parquet có **7 cột**:

| # | Cột | Kiểu | Ý nghĩa |
|---:|---|---|---|
| 1–6 | `item_key`, `reviewerID`, `asin`, `rating`, `unixReviewTime`, `domain` | như trên | Giữ nguyên từ dữ liệu gốc |
| 7 | `split` | string | `train` / `val` / `test` |

Tổng sau split: **33,800,272 dòng · 7 cột** = 28,648,452 train + 2,575,910 val + 2,575,910 test. (`user_idx`/`item_idx` không nằm trong parquet; chúng xuất hiện ở bước prep npz dạng mảng compact.)

## 3. Dữ liệu dùng trong demo

| Mục đích | Nguồn | Schema / kích thước |
|---|---|---|
| Tab **Model Demo** (top-10, 3 model cùng user) | `model_demo/demo_products.json` | 101 dòng · 9 cột: `name`, `category`, `subcategory`, `brand`, `price`, `image`, `asin`, `candidate`, `category_label` |
| Demo ngoại tuyến `demo_clean_rerank.py` | `Kaggle/outputs/sasrec_clean_test_scores_fp16.npy`, `als_clean_test_scores_fp16.npy`, `model_demo/listwise_mlp_10ep.pt` | Điểm `[N, 101]` (cột 0 = đáp án) + state dict MLP 705 tham số |
| Tab **Gợi ý** / resolve metadata | `app/artifacts_combined/item_metadata.db` → bảng `items` | 930,677 dòng · 15 cột: `item_idx`, `asin`, `title`, `brand`, `category`, `price`, `description`, `feature`, `also_buy`, `also_view`, `metadata_source`, `product_text`, `image_url`, `in_stock`, `domain` |
| Lịch sử click phía backend | `app/artifacts_combined/demo_events.db` → bảng `events` | 5 cột: `id`, `user_idx`, `item_idx`, `action`, `ts` |
| Đăng nhập demo | `app/artifacts_combined/demo_auth.db` → bảng `users` | 4 cột: `username`, `salt`, `pwd_hash`, `user_idx` |
| Chip user mẫu `/users/sample` | fallback trong API | 5 cột: `customer_id`, `user_idx`, `label`, `tier`, `interactions` |

Ghi chú: giao diện hiện tại nhập lịch sử trực tiếp bằng item ID, nên `demo_events.db` là phần backend cũ; nguồn ảnh hiển thị luôn lấy từ `item_metadata.db`, không dùng ảnh placeholder.

## 4. Pipeline dữ liệu nội dung (SBERT — nhánh content-based)

```mermaid
flowchart TD
    M["nguynteo/mateea<br/>combined_cb_prep/meta_text.parquet<br/>(tách riêng khỏi train_reviews.parquet)"] --> A["Ánh xạ item_idx 1..930,677<br/>pd.factorize(sort=False) từ minhteonguyn/data-prep<br/>Books: 1..743,625 · Electronics: 743,626..930,677"]
    A --> C["Coverage: 930,488 / 930,677 (99.98%)<br/>Books 99.99% · Electronics 99.94%"]
    C --> E["all-MiniLM-L6-v2 (frozen, 384-d, L2-norm, fp16)<br/>sbert_clean_item_emb_fp16.npy"]
    E --> U["User profile = mean L2-norm vector lịch sử<br/>Val: tr · Test: tr + va (loại target)"]
    U --> S["Cosine score trên candidate 1+100 (seed 2027)<br/>sbert_clean_{val,test}_scores_fp16.npy"]
```

**Lý do không chia train/val/test riêng cho dữ liệu content:**
- `all-MiniLM-L6-v2` là encoder pretrained **đóng băng** (không fine-tune trên dữ liệu Amazon), chỉ ánh xạ mô tả sản phẩm sang vector 384 chiều.
- Đánh giá vẫn tuân thủ chặt chẽ cùng split **leave-last-out** của tương tác: hồ sơ user chỉ trung bình các item trong `tr` (val) hoặc `tr + va` (test), không chứa đáp án.
- Tầng fusion (`Early`, `Listwise`, `In-Block Gated`) chỉ học trên `val` (`500,000` user), đóng băng và chấm `full test` (`2,428,022` user) đúng 1 lần.
- Nguồn: kernel `minhteonguyn/sbert-clean-930k-eval` (`scriptVersionId=386379434`), `Kaggle/outputs/sbert_clean/sbert_clean_coverage.json`, `docs/results/bao_cao_sbert.md`.
