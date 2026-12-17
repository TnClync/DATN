# Chạy demo recommendation (có login + đếm tương tác)

## 1. Chuẩn bị artifacts

Demo **chỉ dùng artifact 5-core Books+Electronics combined**, nằm ở `artifacts_combined/` (mặc định trong `src/config.py`). Thư mục `artifacts/` cũ không được đọc.

Tạo lại từ output Kaggle đã tải về `~/Downloads/datn_models`:

```bash
docker run --rm -i -e DATN_ROOT="$PWD" -e DATN_ARTIFACTS_DIR="$PWD/artifacts_combined" \
  -v "$PWD:/workspace" -v "$HOME/Downloads/datn_models:/models" \
  -w /workspace datn-datn-demo:latest \
  python scripts/demo/build_combined_artifacts.py
```

Script chỉ copy ALS/BPR/LightGCN/SBERT đã train trên combined, build `user_history.db` từ 5-core train theo đúng mapping factorize, và build metadata từ `item_content_text.parquet`.

## 2. Chạy local

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Mở http://localhost:8000 . Đăng nhập `demo` / `demo123` (hoặc Đăng ký để tạo user mới).

## 3. Chạy Docker

```bash
docker compose up --build
```

Mở http://localhost:8000 . Compose mount `./artifacts_combined` vào `/app/artifacts` trong container nên DB login/click vẫn lưu tại `artifacts_combined/demo_auth.db`, `artifacts_combined/demo_events.db`.

## 4. Cách demo hoạt động

- Login: username/password lưu trong SQLite `artifacts_combined/demo_auth.db` (salted SHA-256, **chỉ cho demo**, không dùng production).
- Mỗi user liên kết với một `user_idx` trong combined (demo tự chọn user có >=5 tương tác train).
- Khi bấm vào sản phẩm hoặc nút **+ Cart**, event được ghi vào `artifacts_combined/demo_events.db`; số tương tác = lịch sử train (`user_history.db`) + các click/cart của phiên demo.
- `/recommend` dùng history đó để tạo embedding user và xếp hạng; nếu history < 5 thì trả thông báo “chưa đủ tương tác”.

## 5. API chính

- `POST /auth/register` `{username,password}` → token
- `POST /auth/login` `{username,password}` → token
- `POST /interact` `{token,item_idx,action}` → cập nhật history_size
- `POST /recommend` `{...,"token":"..."}` → gợi ý theo user đã login
