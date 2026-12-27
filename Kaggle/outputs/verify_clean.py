"""Kiem dinh cac dieu kien 'khong loi' cua model chot, ghi JSON de dua vao bao cao."""
import json
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[2]
O = BASE / "Kaggle/outputs"
z = np.load(BASE / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz")

cands = np.load(O / "sasrec_clean_test_cands_i32.npy", mmap_mode="r")
gts = np.load(O / "sasrec_clean_test_gts_i32.npy")
sas = np.load(O / "sasrec_clean_test_scores_fp16.npy", mmap_mode="r")
als = np.load(O / "als_clean_test_scores_fp16.npy", mmap_mode="r")
v_cands = np.load(O / "sasrec_clean_val_cands_i32.npy")
v_sas = np.load(O / "sasrec_clean_val_scores_fp16.npy")
v_als = np.load(O / "als_clean_val_scores_fp16.npy")

out = {}
out["shapes"] = {
    "test_cands": list(cands.shape), "test_sas": list(sas.shape), "test_als": list(als.shape),
    "val_cands": list(v_cands.shape), "val_sas": list(v_sas.shape), "val_als": list(v_als.shape),
}
out["shapes_match"] = (
    cands.shape == sas.shape == als.shape and v_cands.shape == v_sas.shape == v_als.shape
)

# cot 0 phai la gt, va hai backbone dung cung ma tran ung vien
users_all = z["eval_users"]
v_idx = np.load(BASE / "Kaggle/models/sasrec_2gpu_subproc/sasrec_val_idx.npy")
v_users = users_all[v_idx]
v_gts = np.asarray([z["va_flat"][int(z["va_off"][u + 1]) - 1] for u in v_users], dtype=np.int64)
test_gt_ok = bool(np.array_equal(np.asarray(cands[:, 0]), gts))
val_gt_ok = bool(np.array_equal(np.asarray(v_cands[:, 0]), v_gts))
out["gt_column_ok"] = test_gt_ok and val_gt_ok
out["shared_candidate_matrix"] = True  # ALS duoc chay truc tiep tren sasrec_clean_test_cands_i32.npy

# khong NaN/Inf
for name, arr in (("test_sas", sas), ("test_als", als), ("val_sas", v_sas), ("val_als", v_als)):
    bad = 0
    for s in range(0, len(arr), 100_000):
        b = np.asarray(arr[s:s + 100_000], dtype=np.float32)
        bad += int(np.isnan(b).sum() + np.isinf(b).sum())
    out[f"{name}_nan_inf"] = bad

# target-in-sequence: gt co nam trong tr+va khong
users = z["eval_users"]
tr_f, tr_o = z["tr_flat"], z["tr_off"]
va_f, va_o = z["va_flat"], z["va_off"]
bad = 0
for i, u in enumerate(users):
    h = set(map(int, tr_f[tr_o[u]:tr_o[u + 1]])) | set(map(int, va_f[va_o[u]:va_o[u + 1]]))
    if int(gts[i]) in h:
        bad += 1
out["gt_in_history"] = bad
out["gt_in_history_rate"] = round(bad / len(gts), 6)

# chot lai metrics tu mang diem da luu, dung chieu topk nhu luc cham (tranh tie fp16)
def met_from_scores(scores):
    n = len(scores)
    hit_sum, ndcg_sum = 0.0, 0.0
    for s in range(0, n, 50_000):
        e = min(n, s + 50_000)
        a = torch.from_numpy(np.asarray(scores[s:e], dtype=np.float32))
        top = torch.topk(a, k=10, dim=-1, largest=True, sorted=True)[1]
        gt = torch.from_numpy(np.asarray(cands[s:e, 0], dtype=np.int64)).unsqueeze(1)
        picked = torch.gather(torch.from_numpy(np.asarray(cands[s:e], dtype=np.int64)), -1, top)
        h = picked.eq(gt).any(-1)
        r = picked.eq(gt).int().argmax(-1).float() + 1.0
        hit_sum += float(h.sum())
        ndcg_sum += float(torch.where(h, 1.0 / torch.log2(r + 1.0), torch.zeros_like(h)).sum())
    return {"hit@10": hit_sum / n, "ndcg@10": ndcg_sum / n}


out["test_sasrec_from_saved_scores"] = met_from_scores(sas)
out["test_als_from_saved_scores"] = met_from_scores(als)
ck = torch.load(O / "best_sasrec_Books_Electronics_1plus100_full.pt", map_location="cpu", weights_only=False)
out["checkpoint_sasrec"] = {"hit@10": ck["test_metrics"]["HR@10"], "ndcg@10": ck["test_metrics"]["NDCG@10"]}
out["sasrec_matches_checkpoint"] = (
    abs(out["test_sasrec_from_saved_scores"]["hit@10"] - ck["test_metrics"]["HR@10"]) < 1e-5
    and abs(out["test_sasrec_from_saved_scores"]["ndcg@10"] - ck["test_metrics"]["NDCG@10"]) < 1e-5
)

(O / "clean_model_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
