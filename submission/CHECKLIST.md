# Bộ nộp báo cáo bản mềm — DATN Deep Hybrid Recommender

| # | Thành phần | Trạng thái | File / nguồn |
|---|---|---|---|
| 1 | File báo cáo (.doc/.pdf) | Có `.docx`; **thiếu PDF** | `01_BaoCao/BaoCao_DATN.docx` (bản Ver2-2, 5 MB, có hình). Bản khác trong repo: `docs/results/BAO_CAO_DATN_FINAL.docx`, `BAO_CAO_DATN_FINAL_EN.docx`, `docs/results/BAO_CAO_DATN.md`. Xuất PDF bằng Word / LibreOffice trước khi nộp. |
| 2 | Source code | Có | `02_SourceCode/DATN_source_73fd664.zip` (153 file code/config, 1,3 MB — toàn bộ file text đã track tại commit `73fd664`). Trọng số/artifact lớn nằm ở mục 3. |
| 3 | File data | Có link tải | Xem `03_Data/DATA_LINKS.md` + `03_Data/demo_products.json`. Không đóng gói 16 GB LFS + 8,1 GB metadata vào zip; tải theo link. |
| 4 | File check đạo văn | **Chưa có** | Cần xuất báo cáo Turnitin / check đạo văn rồi cho vào `04_Check_DaoVan/`. |
| 5 | Phiếu theo dõi tiến độ | Có | `05_Phieu_TienDo/Phieu_TheoDoi_TienDo.xlsx` (sao từ `docs/drafts/Đồ án progress.xlsx`). Nên mở lại điền đủ mã nhóm/mốc trước khi nộp. |
| 6 | POSTER + link poster mẫu | **Chưa có** | Cần tạo poster và bổ sung link poster mẫu của lớp/Khoa vào `06_Poster/`. |

## Cách lấy dữ liệu (mục 3)

1. **Artifact demo (~16 GB, Git LFS)**: `git clone https://github.com/TnClync/DATN.git && cd DATN && git lfs pull`
   (bấm vào file trên GitHub chỉ thấy pointer; phải dùng `git lfs pull`).
2. **Metadata sản phẩm (8,1 GB, ảnh/tên thật)**:
   - [item_metadata.db](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db)
   - [user_history.db (tuỳ chọn)](https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db)
   Chép vào `app/artifacts_combined/`, hoặc chạy snippet `hf_hub_download` trong `README.md` mục 2.2.
3. **Dữ liệu thô 5-core (chỉ khi tự huấn luyện lại)**:
   - [minhteonguyn/data-prep](https://www.kaggle.com/datasets/minhteonguyn/data-prep)
   - [nguynteo/5-core](https://www.kaggle.com/datasets/nguynteo/5-core)
   - [nguynteo/lastreview](https://www.kaggle.com/datasets/nguynteo/lastreview)
   - [nguynteo/mateea](https://www.kaggle.com/datasets/nguynteo/mateea)

Chi tiết đầy đủ: `README.md` mục 2.
