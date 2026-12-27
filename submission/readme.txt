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
tren Amazon Reviews 2018 (Books & Electronics), danh gia giao thuc 1+100 (seed 2027).

Ket qua (test, 2.428.022 user)
------------------------------
- ALS: HR@10 0.6887, NDCG@10 0.5351
- SASRec: HR@10 0.7070, NDCG@10 0.4900
- BPR-MF: HR@10 0.7444, NDCG@10 0.5403
- SBERT: HR@10 0.4987, NDCG@10 0.3022
- Listwise MLP 2 nhanh: HR@10 0.7661, NDCG@10 0.5830
- Listwise MLP + SBERT (chot): HR@10 0.8009, NDCG@10 0.6122

Cau truc luu tru
----------------
- GitHub (code demo, notebooks, tai lieu): https://github.com/TnClync/DATN
- Hugging Face (toan bo data, model, ket qua): https://huggingface.co/datasets/Clync/datn-deep-hybrid-recommender-data
  + New Data/  : du lieu Amazon Books + Electronics 5-core da xu ly
  + artifacts/ : item_metadata.db, user_history.db, sbert_item_embeddings_f16.npy, listwise_mlp_3b_sbert.pt
  + models/    : trong so & diem precompute theo tung buoc (01_data_prep -> 07_hybrid_bpr)
  + results/   : JSON metrics, CI95, history.csv, log huan luyen va audit chong leak

Huong dan chay demo
-------------------
Yeu cau: Python 3.10+, Git, RAM 8 GB+ (khuyen nghi 16 GB), ~15 GB o dia. Khong can GPU.

Buoc 1: Lay ma nguon
   git clone https://github.com/TnClync/DATN.git
   cd DATN

Buoc 2: Cai moi truong
   python3 -m venv .venv
   . .venv/bin/activate        (Windows: .venv\Scripts\activate)
   pip install -r requirements.txt
   (Hoac: uv sync)

Buoc 3: Tai toan bo du lieu & mo hinh chay demo tu Hugging Face
   python scripts/download_demo_data.py
   (Tu dong bo qua file da co; khong can Kaggle token hay Git LFS.)

Buoc 4: Chay server
   uvicorn app.src.api.main:app --host 0.0.0.0 --port 8000

- Web UI: http://localhost:8000 (dang nhap: demo / demo123)
- Demo model chot (offline): http://localhost:8000/demo/clean?n=10&offset=0&model=3b
- CLI: python scripts/demo_clean_rerank.py --n 10

Luu y
-----
- /demo/clean dung diem precompute 1+100 (offline). /recommend la realtime theo history nhap vao.
- Neu thieu SBERT embedding dung anh xa 930.677 item thi /recommend tu fallback 2 nhanh.
- Xem ban do day du tai MODEL_GUIDE.md trong repo GitHub.
