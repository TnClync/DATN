# Sơ đồ xử lý dữ liệu — Amazon Books + Electronics

```mermaid
flowchart TD
    A["TRƯỚC XỬ LÝ — raw<br/>71,737,662 dòng · 6 cột<br/><br/>1. item_key = domain::asin<br/>2. reviewerID<br/>3. asin<br/>4. rating<br/>5. unixReviewTime<br/>6. domain"] --> B

    B["XỬ LÝ<br/>• dedup theo (user, item), giữ lần mới nhất<br/>• 5-core 2 chiều: user ≥ 5, item ≥ 5, lặp đến hội tụ<br/>• sắp xếp theo unixReviewTime trong từng user"] --> C

    C["SAU 5-CORE<br/>37,356,341 dòng · vẫn 6 cột<br/>2,807,579 user · 930,940 item"] --> D

    D["SAU CHIA SPLIT<br/>33,800,272 dòng · 7 cột<br/>= 6 cột gốc + split"]

    D --> T["TRAIN<br/>28,648,452 dòng · 84.8%<br/>i1 … i(n-2)"]
    D --> V["VAL<br/>2,575,910 dòng · 7.6%<br/>i(n-1)"]
    D --> TE["TEST<br/>2,575,910 dòng · 7.6%<br/>i_n"]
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

Sau 5-core vẫn giữ nguyên 6 cột ở trên: **37,356,341 dòng**, 2,807,579 user, 930,940 item.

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
