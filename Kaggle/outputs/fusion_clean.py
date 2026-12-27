"""ALS test/val + SASRec val tren cung candidate matrix, roi fit early MLP (val -> test 1 lan)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "Kaggle/outputs"
sys.path.insert(0, str(OUT))
from score_sasrec_clean import SASRec  # noqa: E402

NPZ = BASE / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"
CKPT = OUT / "best_sasrec_Books_Electronics_1plus100_full.pt"
ALS_U = BASE / "Kaggle/models/als_implicit_cpu/als_user_factors_aligned.npy"
ALS_V = BASE / "Kaggle/models/als_implicit_cpu/als_item_factors_aligned.npy"
VAL_IDX = BASE / "Kaggle/models/sasrec_2gpu_subproc/sasrec_val_idx.npy"  # optional subset; mac dinh dung full val
USE_FULL_VAL = True
TEST_CANDS = OUT / "sasrec_clean_test_cands_i32.npy"
SEED, EVAL_SEED = 42, 2027
MLP_EPOCHS, MLP_LR, KS = 5, 1e-3, (5, 10, 20)


def rank_metrics(ranks):
    return {
        "n": int(len(ranks)),
        **{f"hit@{k}": float((ranks < k).mean()) for k in KS},
        **{f"ndcg@{k}": float(((1.0 / np.log2(ranks + 2.0)) * (ranks < k)).mean()) for k in KS},
        "mrr": float((1.0 / (ranks + 1.0)).mean()),
    }


def metrics_from_scores(scores):
    s = np.asarray(scores, dtype=np.float32)
    return rank_metrics((s[:, 1:] > s[:, :1]).sum(axis=1).astype(np.float32))


def make_cands(users, gts, seen, num_items, seed, neg=100, extra=24):
    """Y hệt Eval1Plus100Dataset trong notebook train."""
    n = len(users)
    out = np.empty((n, neg + 1), dtype=np.int32)
    rng = np.random.default_rng(seed)
    pool = rng.integers(1, num_items + 1, size=(n, neg + extra), dtype=np.int64)
    for i in range(n):
        gt, forbidden = int(gts[i]), seen[i]
        picked, local = [], set()
        for x in pool[i]:
            xi = int(x)
            if xi != gt and xi != 0 and xi not in forbidden and xi not in local:
                picked.append(xi)
                local.add(xi)
                if len(picked) == neg:
                    break
        while len(picked) < neg:
            for x in rng.integers(1, num_items + 1, size=neg * 2, dtype=np.int64):
                xi = int(x)
                if xi != gt and xi != 0 and xi not in forbidden and xi not in local:
                    picked.append(xi)
                    local.add(xi)
                    if len(picked) == neg:
                        break
        out[i, 0] = gt
        out[i, 1:] = np.asarray(picked, dtype=np.int32)
    return out


def score_sasrec(model, users, hist, cands, seq_len, B=2048):
    out = np.empty((len(users), cands.shape[1]), dtype=np.float16)
    for s in range(0, len(users), B):
        e = min(len(users), s + B)
        seq = np.zeros((e - s, seq_len), dtype=np.int64)
        for j in range(s, e):
            h = np.asarray(hist[j])[-seq_len:]
            seq[j - s, -len(h):] = h
        with torch.inference_mode():
            sc = model("score", torch.from_numpy(seq), candidates=torch.from_numpy(np.asarray(cands[s:e], dtype=np.int64)))
        out[s:e] = sc.numpy().astype(np.float16)
    return out


def score_als(U, V, users, cands, B=16384):
    out = np.empty((len(users), cands.shape[1]), dtype=np.float16)
    for s in range(0, len(users), B):
        e = min(len(users), s + B)
        u = np.asarray(U[users[s:e]], dtype=np.float32)
        # candidate la item ID 1-based; factor V co num_items row (0-based)
        v = np.asarray(V[np.asarray(cands[s:e], dtype=np.int64) - 1], dtype=np.float32)
        out[s:e] = np.einsum("bd,bkd->bk", u, v).astype(np.float16)
    return out


def build_pair_features(sas_b, als_b):
    s, a = sas_b.astype(np.float32, copy=False), als_b.astype(np.float32, copy=False)
    s_z = (s - s.mean(axis=1, keepdims=True)) / np.maximum(s.std(axis=1, keepdims=True), 1e-6)
    a_z = (a - a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-6)
    d = max(1, s.shape[1] - 1)
    s_r = np.argsort(np.argsort(s, axis=1), axis=1).astype(np.float32) / d
    a_r = np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float32) / d
    return np.stack([s_z, a_z, s_r, a_r, s_r - a_r, s_r * a_r], axis=-1)


class EarlyScorerMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(sas_val, als_val):
    torch.manual_seed(SEED)
    n = len(sas_val)
    step = max(1, n // 20_000)
    indices = list(range(0, n, step))
    model = EarlyScorerMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    for ep in range(1, MLP_EPOCHS + 1):
        rng.shuffle(indices)
        model.train()
        for s in range(0, len(indices), 256):
            sub = indices[s:s + 256]
            fb = build_pair_features(np.asarray(sas_val[sub], dtype=np.float32), np.asarray(als_val[sub], dtype=np.float32))
            neg = rng.integers(1, fb.shape[1], size=(fb.shape[0],))
            x = torch.from_numpy(np.concatenate([fb[:, 0, :], fb[np.arange(fb.shape[0]), neg, :]], axis=0))
            y = torch.cat([torch.ones(fb.shape[0]), torch.zeros(fb.shape[0])])
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
    return model.eval()


def main():
    t0 = time.time()
    if not TEST_CANDS.exists():
        raise FileNotFoundError(f"Chua co {TEST_CANDS}; chay score_sasrec_clean.py truoc.")
    z = np.load(NPZ)
    num_items = int(z["num_items"][0])
    users = z["eval_users"]
    tr_flat, tr_off = z["tr_flat"], z["tr_off"]
    va_flat, va_off = z["va_flat"], z["va_off"]
    te_flat, te_off = z["te_flat"], z["te_off"]

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = SASRec(num_items, cfg["d_model"], cfg["seq_len"], cfg["num_blocks"], cfg["num_heads"], cfg["dropout"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    U = np.load(ALS_U, mmap_mode="r")
    V = np.load(ALS_V, mmap_mode="r")
    print(f"loaded, num_items={num_items}, ALS U={U.shape} V={V.shape}", flush=True)

    report = {"checkpoint_test_metrics": ck["test_metrics"]}

    # --- test: dung lung ung vien da duoc SASRec clean sinh ra ---
    test_cands = np.load(TEST_CANDS, mmap_mode="r")
    test_gts = np.load(OUT / "sasrec_clean_test_gts_i32.npy")
    test_sas = np.load(OUT / "sasrec_clean_test_scores_fp16.npy", mmap_mode="r")
    test_als = score_als(U, V, users, test_cands)
    np.save(OUT / "als_clean_test_scores_fp16.npy", test_als)
    report["test_als_on_clean_cands"] = metrics_from_scores(test_als)
    print("ALS test:", json.dumps(report["test_als_on_clean_cands"]), flush=True)

    # --- val: cung scheme 1+100, seed 2026, history = tr_flat ---
    # Mac dinh full val (khop notebook train). Dat USE_FULL_VAL=False de dung 50k subset.
    if USE_FULL_VAL:
        v_users = users
    else:
        v_idx = np.load(VAL_IDX)
        v_users = users[v_idx]
    v_gts = np.asarray([va_flat[int(va_off[u + 1]) - 1] for u in v_users], dtype=np.int64)
    v_seen = [
        set(map(int, tr_flat[tr_off[u]:tr_off[u + 1]])) | set(map(int, va_flat[va_off[u]:va_off[u + 1] - 1]))
        for u in v_users
    ]
    v_hist = [np.asarray(tr_flat[tr_off[u]:tr_off[u + 1]]) for u in v_users]
    v_cands = make_cands(v_users, v_gts, v_seen, num_items, EVAL_SEED - 1)
    np.save(OUT / "sasrec_clean_val_cands_i32.npy", v_cands)
    bad = sum(1 for i, u in enumerate(v_users) if int(v_gts[i]) in set(map(int, v_hist[i])))
    print(f"val gt in history: {bad}/{len(v_users)}", flush=True)

    val_sas = score_sasrec(model, v_users, v_hist, v_cands, cfg["seq_len"])
    val_als = score_als(U, V, v_users, v_cands)
    np.save(OUT / "sasrec_clean_val_scores_fp16.npy", val_sas)
    np.save(OUT / "als_clean_val_scores_fp16.npy", val_als)
    report["val_sasrec"] = metrics_from_scores(val_sas)
    report["val_als"] = metrics_from_scores(val_als)
    report["val_gt_in_history"] = bad
    print("SASRec val:", json.dumps(report["val_sasrec"]), flush=True)
    print("ALS val:", json.dumps(report["val_als"]), flush=True)

    # --- fit tren val, cham test mot lan ---
    mlp = fit_mlp(val_sas, val_als)
    torch.save(mlp.state_dict(), OUT / "early_mlp_clean_state.pt")
    n = len(test_sas)
    ranks = np.empty(n, dtype=np.float32)
    B = 16384
    for s in range(0, n, B):
        e = min(n, s + B)
        fb = build_pair_features(np.asarray(test_sas[s:e], dtype=np.float32), np.asarray(test_als[s:e], dtype=np.float32))
        with torch.inference_mode():
            sc = mlp(torch.from_numpy(fb)).numpy()
        ranks[s:e] = (sc[:, 1:] > sc[:, :1]).sum(axis=1)
    report["test_early_mlp_clean"] = rank_metrics(ranks)
    report["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "fusion_clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "checkpoint_test_metrics"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
