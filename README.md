# Deep Hybrid Recommender System (DATN)

Hệ thống gợi ý lai sâu (**Deep Hybrid Recommender**) cho dữ liệu Amazon Reviews Books & Electronics (~45,6M tương tác train, 22M users × 3,7M items).

## Cài đặt & Chạy Demo nhanh (trên máy mới)

> Chi tiết phần cứng và danh sách artifact xem thêm tại [DEMO_REQUIREMENTS.md](DEMO_REQUIREMENTS.md).

### 1. Clone repo
```bash
git clone https://github.com/TnClync/DATN.git
cd DATN
```

### 2. Cài thư viện (Khuyên dùng `uv`)
```bash
uv sync
# (Tuỳ chọn) nếu muốn chạy test / script báo cáo: uv sync --extra dev
```
<details>
<summary>Hoặc dùng <code>pip</code> truyền thống</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
</details>

### 4. Chạy Demo
```bash
# Chạy Web Demo (giao diện đã build sẵn tại app/frontend/dist/)
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt:
* **Web UI:** http://localhost:8000
* **API Docs (Swagger):** http://localhost:8000/docs

Hoặc test nhanh qua CLI:
```bash
uv run python scripts/run_demo.py --customer-id 12345 --top-k 10
```

---

## Các mô hình chính
