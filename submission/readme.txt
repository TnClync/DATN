DO AN TOT NGHIEP
================

Thong tin
---------
- De tai: Developing a Hybrid Deep Learning-Based Recommendation Model for E-Commerce
- Sinh vien: Nguyen Minh Tuan (523H0191), Nguyen Gia Nhat Khanh (523H0149)
- GVHD: TS. Ho Thi Linh
- Khoa CNTT - Dai hoc Ton Duc Thang

Mo ta
-----
He goi y lai ALS + SASRec + SBERT, rerank bang Listwise MLP 3 nhanh (14 feature, 1.025 params)
tren Amazon Reviews 2018 (Books & Electronics), danh gia giao thuc 1+100.

Ket qua (test, 2.428.022 user)
------------------------------
- ALS: HR@10 0.6887, NDCG@10 0.5351
- SASRec: HR@10 0.7070, NDCG@10 0.4900
- BPR-MF: HR@10 0.7444, NDCG@10 0.5403
- SBERT: HR@10 0.4987, NDCG@10 0.3022
- Listwise MLP 2 nhanh: HR@10 0.7661, NDCG@10 0.5830
- Listwise MLP + SBERT (chot): HR@10 0.8009, NDCG@10 0.6122

Cau truc thu muc nop
--------------------
- baocao.docx / baocao.pdf: bao cao
- kehoach.pdf: ke hoach (ban scan co chu ky GVHD) [can bo sung]
- baocao - turnitin.pdf: ket qua Turnitin [can bo sung]
- source_code/: ma nguon da loai bo file rac
- submission/03_Data/DATA_LINKS.md: link tai du lieu lon
- readme.txt: huong dan chay

Tai du lieu / artifact lon
--------------------------
1. Artifact demo (Git LFS, ~16 GB) - tu repo:
   git lfs install
   git clone https://github.com/TnClync/DATN.git
   cd DATN
   git lfs pull

2. Metadata/embedding (Hugging Face):
   - item_metadata.db (8.1 GB): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/item_metadata.db
     -> dat vao app/artifacts_combined/item_metadata.db
   - user_history.db (358 MB, tuy chon): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/user_history.db
   - sbert_item_embeddings_f16.npy (682 MB): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/resolve/main/artifacts/sbert/sbert_item_embeddings_f16.npy
     -> dat vao artifacts/sbert/sbert_item_embeddings_f16.npy

3. Du lieu goc:
   - Amazon Review Data 2018: https://nijianmo.github.io/amazon/index.html (Books, Electronics, 5-core)
   - New Data da xu ly (~15 GB): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data/tree/main/New%20Data

Huong dan chay demo
-------------------
Yeu cau: Python 3.10+, Git + Git LFS.

Buoc 1: Lay code + artifact LFS
   git lfs install && git clone https://github.com/TnClync/DATN.git && cd DATN && git lfs pull

Buoc 2: Cai moi truong
   python3 -m venv .venv
   . .venv/bin/activate
   pip install -r requirements.txt

Buoc 3: Tai metadata (muc 2 o tren) vao dung duong dan.

Buoc 4: Chay
   uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000

- Web UI: http://localhost:8000
- Demo model chot (offline): http://localhost:8000/demo/clean?n=10&offset=0&model=3b
- CLI: python scripts/demo_clean_rerank.py --n 10

Luu y
-----
- /demo/clean dung diem precompute 1+100 (offline). /recommend la realtime theo history nhap vao.
- Neu thieu SBERT embedding dung anh xa 930.677 item thi /recommend tu fallback 2 nhanh.
