#!/usr/bin/env python
"""Train HAGR (LightGCN + SASRec + gated fusion) on DATN 5-core compact split (all interactions, no rating filter) with shared 1+99 protocol."""
from __future__ import annotations
import gc, json, math, os, platform, random, subprocess, sys, time
from pathlib import Path

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
MAX_SEQ_LEN = 50
EMB_DIM = 64
GCN_LAYERS = 2
SAS_LAYERS = 2
SAS_HEADS = 4
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 1e-4
EMB_REG = 1e-4
BATCH_SIZE = 512
GRAD_ACCUM = 4
EPOCHS = 10
PATIENCE = 3
NEG_SIZE = 64
N_TRAIN_WINDOWS = 1_200_000
N_VAL_USERS = 5_000
KS = (5, 10, 20)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IN = Path("/kaggle/input")
OUT = Path("/kaggle/working")
ART = OUT / "artifacts" / "hagr"
ART.mkdir(parents=True, exist_ok=True)

def _resolve_prepped():
    for cand in [Path(IN)/'data-prep'/'5core_prepped', Path(IN)/'5core_prepped', Path(IN)/'datasets'/'minhteonguyn'/'data-prep'/'5core_prepped']:
        if (cand/'Books'/'train.parquet').exists(): return cand
    for pth in Path(IN).rglob('Books/train.parquet'):
        cand=pth.parent.parent
        if (cand/'Electronics'/'train.parquet').exists(): return cand
    return None
PREPPED=_resolve_prepped()
if PREPPED is not None:
    DOMAINS=['Books','Electronics']; tr_parts=[]; va_parts=[]; te_parts=[]; u_off=i_off=0
    for domain in DOMAINS:
        tr=pd.read_parquet(PREPPED/domain/'train.parquet', columns=['reviewerID','asin','unixReviewTime','rating'])
        va=pd.read_parquet(PREPPED/domain/'val.parquet',   columns=['reviewerID','asin'])
        te=pd.read_parquet(PREPPED/domain/'test.parquet',  columns=['reviewerID','asin'])
        u_raw=pd.concat([tr['reviewerID'],va['reviewerID'],te['reviewerID']], ignore_index=True)
        i_raw=pd.concat([tr['asin'],va['asin'],te['asin']], ignore_index=True)
        _,uuniq=pd.factorize(u_raw, sort=False); _,iuniq=pd.factorize(i_raw, sort=False)
        n_u=len(uuniq); n_i=len(iuniq)
        def map_df(df, cols):
            out=pd.DataFrame({'user_idx': pd.Categorical(df['reviewerID'], categories=uuniq).codes.astype(np.int64)+u_off,
                              'item_idx': pd.Categorical(df['asin'], categories=iuniq).codes.astype(np.int64)+i_off})
            for c in cols:
                if c in df.columns: out[c]=df[c].values
            return out
        tr_parts.append(map_df(tr,['unixReviewTime','rating'])); va_parts.append(map_df(va,[])); te_parts.append(map_df(te,[]))
        u_off+=n_u; i_off+=n_i
        del tr,va,te,u_raw,i_raw,uuniq,iuniq; gc.collect()
    train_df=pd.concat(tr_parts, ignore_index=True); val_df=pd.concat(va_parts, ignore_index=True); test_df=pd.concat(te_parts, ignore_index=True)
    n_users,n_items=u_off,i_off; BASE=PREPPED
    log(f"base={BASE} users={n_users:,} items={n_items:,} device={DEVICE}")
else:
    prep_meta_path = next(IN.rglob("split_metadata.json"))
    BASE = prep_meta_path.parent
    meta = json.loads(prep_meta_path.read_text())
    n_users, n_items = int(meta["num_users"]), int(meta["num_items"])
    val_df = pq.read_table(BASE / "data/validation" / "part-00000.parquet", columns=["user_idx", "item_idx"]).to_pandas()
    test_df = pq.read_table(BASE / "data/test" / "part-00000.parquet", columns=["user_idx", "item_idx"]).to_pandas()
    train_df = pq.read_table(BASE / "data/train" / "part-00000.parquet",
                             columns=["user_idx", "item_idx", "unixReviewTime", "rating"]).to_pandas()
    log(f"base={BASE} users={n_users:,} items={n_items:,} device={DEVICE}")

# ---------- load train (compact) ----------
if 'train_df' in locals() and isinstance(train_df, pd.DataFrame):
    _PREPPED = None
    log(f"STEP 2/7: load train rows={len(train_df):,}")
else:
    _train_old = BASE / "data/train/part-00000.parquet"
    if _train_old.exists():
        _PREPPED = None
        train_df = pq.read_table(_train_old, columns=["user_idx", "item_idx", "unixReviewTime", "rating"]).to_pandas()
    else:
        _pf = next(f for f in sorted(BASE.glob("*.parquet")) if "split" in pq.read_schema(f).names)
        _PREPPED = pq.read_table(_pf).to_pandas()
        log(f"loaded prepped file: {_pf.name} rows={len(_PREPPED):,}")
        train_df = _PREPPED[_PREPPED["split"] == "train"][["user_idx", "item_idx", "unixReviewTime", "rating"]].reset_index(drop=True)
    log(f"STEP 2/7: load train rows={len(train_df):,}")
train_df = train_df.sort_values(["user_idx", "unixReviewTime", "item_idx"], kind="mergesort")
u_sorted = train_df["user_idx"].to_numpy(np.int32)
i_sorted = train_df["item_idx"].to_numpy(np.int32)
t_sorted = train_df["unixReviewTime"].to_numpy(np.float64)
r_sorted = train_df["rating"].to_numpy(np.float32)
del train_df
gc.collect()
counts = np.bincount(u_sorted, minlength=n_users).astype(np.int64)
starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
assert int(counts.sum()) == len(u_sorted)
log(f"STEP 3/7: user starts built; users with train={int((counts>0).sum()):,} min/max train len={int(counts[counts>0].min())}/{int(counts.max())}")

# ---------- graph construction: recency + rating weighted undirected bipartite graph ----------
# Hold out each user's last train interaction (for counts >= 2) as leak-free training targets
# so the target edge is NEVER present in adj during training (prevents 1-hop memorization).
t0 = time.time()
N_NODES = n_users + n_items
eligible_u = np.where(counts >= 2)[0].astype(np.int64)
is_graph_edge = np.ones(len(u_sorted), dtype=bool)
is_graph_edge[starts[eligible_u] + counts[eligible_u] - 1] = False
u_g_arr = u_sorted[is_graph_edge]
i_g_arr = i_sorted[is_graph_edge]
t_g_arr = t_sorted[is_graph_edge]
r_g_arr = r_sorted[is_graph_edge]
u_max_t = np.zeros(n_users, dtype=np.float64)
np.maximum.at(u_max_t, u_g_arr, t_g_arr)
dt_years = np.maximum(0.0, (u_max_t[u_g_arr] - t_g_arr) / (365.0 * 86400.0))
w_edge = ((0.5 + 0.5 * np.clip(r_g_arr, 1.0, 5.0) / 5.0) * np.exp(-0.3 * dt_years)).astype(np.float32)
# per-user recency before deleting timestamps
_ts_df = pd.DataFrame({'user_idx': u_sorted.astype(np.int64), 'unixReviewTime': t_sorted.astype(np.float64)})
last_ts = np.zeros(n_users, dtype=np.float32)
_grp = _ts_df.groupby("user_idx", sort=False)["unixReviewTime"].max()
last_ts[_grp.index.to_numpy(np.int64)] = _grp.to_numpy(np.float32)
del _ts_df, _grp
_ts_max = float(last_ts.max()) if last_ts.max() > 0 else 1.0
user_recency = (last_ts / _ts_max).astype(np.float32)
del last_ts
log(f"user_recency built: nonzero={(user_recency>0).sum():,} max={user_recency.max():.4f}")

del u_max_t, dt_years, t_sorted, r_sorted, t_g_arr, r_g_arr, is_graph_edge
u_nodes = u_g_arr.astype(np.int64)
i_nodes = i_g_arr.astype(np.int64) + n_users
src = np.concatenate([u_nodes, i_nodes])
dst = np.concatenate([i_nodes, u_nodes])
w_both = np.concatenate([w_edge, w_edge])
deg = np.bincount(src, weights=w_both, minlength=N_NODES).astype(np.float32)
norm = (w_both / np.sqrt(np.maximum(deg[src] * deg[dst], 1e-12))).astype(np.float32)
user_deg = deg[:n_users]; item_deg = deg[n_users:]
log(f"STEP 4/7: graph map (leak-free recency+rating): nodes={N_NODES:,}; directed_edges={len(src):,} (held out {len(eligible_u):,} targets); w_edge mean={w_edge.mean():.3f}")
del deg, user_deg, item_deg, w_edge, w_both, u_g_arr, i_g_arr
gc.collect()
import scipy
try:
    from scipy.sparse import coo_matrix
    coo = coo_matrix((norm, (src, dst)), shape=(N_NODES, N_NODES), dtype=np.float32)
    del src, dst
    csr = coo.tocsr()
    del coo
    crow = torch.from_numpy(csr.indptr.astype(np.int64))
    col = torch.from_numpy(csr.indices.astype(np.int64))
    vals = torch.from_numpy(csr.data.astype(np.float32))
    adj = torch.sparse_csr_tensor(crow, col, vals, size=(N_NODES, N_NODES)).to(DEVICE)
    del csr, crow, col, vals, norm
    log(f"CSR adjacency shape={tuple(adj.shape)} nnz={adj._nnz():,} built in {time.time()-t0:.1f}s")
except Exception as e:
    log(f"CSR build failed ({e}); fallback COO")
    idx = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    del src, dst
    adj = torch.sparse_coo_tensor(idx, torch.from_numpy(norm), (N_NODES, N_NODES)).coalesce().to(DEVICE)
    del idx, norm
gc.collect()

pop_count = np.bincount(i_sorted, minlength=n_items).astype(np.float32)
pop = torch.tensor(np.log1p(pop_count), dtype=torch.float32, device=DEVICE)
pop = (pop - pop.mean()) / (pop.std() + 1e-8)
del pop_count


# item SBERT (f16 mmap) for content branch
sbert_path = None
for p in IN.rglob("sbert_item_embeddings_f16.npy"):
    sbert_path = p; break
assert sbert_path is not None, "sbert_item_embeddings_f16.npy not found (add content-sbert kernel source)"
item_sbert = np.load(sbert_path, mmap_mode="r")
assert item_sbert.shape == (n_items, 768), f"SBERT shape mismatch {item_sbert.shape}"
log(f"SBERT loaded {item_sbert.shape} dtype={item_sbert.dtype} from {sbert_path}")

# ---------- sampled leak-free training windows (resampled per epoch from held-out last train item) ----------
total_windows = len(eligible_u)
n_win = min(N_TRAIN_WINDOWS, total_windows)
rng = np.random.default_rng(SEED)

def sample_train_windows(rng_w):
    t_w = time.time()
    users_win = rng_w.choice(eligible_u, size=n_win, replace=False)
    users_win.sort()
    seqs_w = np.full((n_win, MAX_SEQ_LEN), n_items, dtype=np.int32)
    targets_w = np.empty(n_win, dtype=np.int32)
    for k, u in enumerate(users_win):
        u = int(u); cnt = int(counts[u]); st = int(starts[u])
        j = cnt - 1
        targets_w[k] = i_sorted[st + j]
        tail = i_sorted[st + max(0, j - MAX_SEQ_LEN):st + j]
        seqs_w[k, :len(tail)] = tail
    log(f"STEP 5/7: sampled {n_win:,} leak-free train windows from {total_windows:,} users in {time.time()-t_w:.1f}s")
    return users_win.astype(np.int32), targets_w, seqs_w

users_train, targets_train, seqs_train = sample_train_windows(rng)

def user_train_seq(u: int) -> np.ndarray:
    """Last MAX_SEQ_LEN train items of user u, right padded (pad id = n_items)."""
    row = np.full(MAX_SEQ_LEN, n_items, dtype=np.int32)
    cnt = int(counts[u]); st = int(starts[u])
    if cnt > 0:
        tail = i_sorted[st + max(0, cnt - MAX_SEQ_LEN):st + cnt]
        row[:len(tail)] = tail
    return row

# ---------- full-catalog val + full test split (no 1+99) ----------
if 'val_df' in locals() and isinstance(val_df, pd.DataFrame):
    val_tbl = val_df[["user_idx", "item_idx"]]
elif _PREPPED is not None:
    val_tbl = _PREPPED[_PREPPED["split"] == "val"][["user_idx", "item_idx"]].reset_index(drop=True)
else:
    val_tbl = pq.read_table(BASE / "data/validation" / "part-00000.parquet", columns=["user_idx", "item_idx"])
val_u_arr = np.asarray(val_tbl["user_idx"].to_numpy(), dtype=np.int64)
val_i_arr = np.asarray(val_tbl["item_idx"].to_numpy(), dtype=np.int64)
del val_tbl
val_all_users = np.sort(np.unique(val_u_arr))
rng_val = np.random.default_rng(SEED + 1)
val_users = np.sort(rng_val.choice(val_all_users, size=min(N_VAL_USERS, len(val_all_users)), replace=False)).astype(np.int64)
val_pos_map = {}
for u, it in zip(val_u_arr, val_i_arr):
    u = int(u)
    if u not in val_pos_map:
        val_pos_map[u] = int(it)
val_pos = np.array([val_pos_map[int(u)] for u in val_users], dtype=np.int64)
del val_pos_map, val_all_users

if 'test_df' in locals() and isinstance(test_df, pd.DataFrame):
    test_tbl = test_df[["user_idx", "item_idx"]]
elif _PREPPED is not None:
    test_tbl = _PREPPED[_PREPPED["split"] == "test"][["user_idx", "item_idx"]].reset_index(drop=True)
else:
    test_tbl = pq.read_table(BASE / "data/test" / "part-00000.parquet", columns=["user_idx", "item_idx"])
test_u_arr = np.asarray(test_tbl["user_idx"].to_numpy(), dtype=np.int64)
test_i_arr = np.asarray(test_tbl["item_idx"].to_numpy(), dtype=np.int64)
del test_tbl
seen_t = np.zeros(n_users, dtype=bool)
keep_tu, keep_tp = [], []
for u, it in zip(test_u_arr, test_i_arr):
    u = int(u)
    if not seen_t[u]:
        seen_t[u] = True
        keep_tu.append(u); keep_tp.append(int(it))
test_users = np.asarray(keep_tu, dtype=np.int64)
test_pos = np.asarray(keep_tp, dtype=np.int64)
del seen_t, keep_tu, keep_tp; gc.collect()

# full history CSR (train + val + test) for masking during full-catalog eval
hist_u = np.concatenate([u_sorted.astype(np.int32), val_u_arr.astype(np.int32), test_u_arr.astype(np.int32)])
hist_i = np.concatenate([i_sorted.astype(np.int32), val_i_arr.astype(np.int32), test_i_arr.astype(np.int32)])
del val_u_arr, val_i_arr, test_u_arr, test_i_arr
h_order = np.argsort(hist_u, kind="mergesort")
hist_u = hist_u[h_order]; hist_i = hist_i[h_order]; del h_order
h_counts = np.bincount(hist_u, minlength=n_users).astype(np.int64)
h_starts = np.concatenate([[0], np.cumsum(h_counts)[:-1]]).astype(np.int64)
del hist_u; gc.collect()

_ex_u = int(test_users[0]); _st = int(starts[_ex_u]); _n = int(counts[_ex_u])
_ex_items = i_sorted[_st:_st + _n][:5].tolist()
log(f"graph map example: user {_ex_u} -> node {_ex_u} (train deg={_n}); "
    f"items {_ex_items} -> nodes {[n_users + int(i) for i in _ex_items]}")
log(f"full-catalog eval ready: val_users={len(val_users):,} test_users={len(test_users):,} total_hist={len(hist_i):,}")

# ---------- model ----------
class HAGR(nn.Module):
    def __init__(self, n_users: int, n_items: int, max_len: int):
        super().__init__()
        self.n_users = n_users; self.n_items = n_items; self.max_len = max_len
        self.user_emb = nn.Embedding(n_users, EMB_DIM)
        self.item_emb = nn.Embedding(n_items + 1, EMB_DIM, padding_idx=n_items)
        self.pos_emb = nn.Embedding(max_len, EMB_DIM)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=EMB_DIM, nhead=SAS_HEADS, dim_feedforward=EMB_DIM * 4,
            dropout=DROPOUT, activation="gelu", batch_first=True, norm_first=True,
        )
        self.seq_encoder = nn.TransformerEncoder(enc_layer, num_layers=SAS_LAYERS)
        # gate input: [u_g, h_seq, n_u, r_u] (proposal)
        self.gate = nn.Sequential(
            nn.Linear(EMB_DIM * 2 + 2, EMB_DIM), nn.GELU(), nn.Linear(EMB_DIM, 3)
        )
        self.content_proj = nn.Linear(768, EMB_DIM, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.5), dtype=torch.float32))
        self.pad_id = n_items
        nn.init.normal_(self.user_emb.weight, std=0.02)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[self.pad_id].zero_()

    def propagate_graph(self, adj):
        x = torch.cat([self.user_emb.weight, self.item_emb.weight[:-1]], dim=0)
        out = x
        for _ in range(GCN_LAYERS):
            x = torch.sparse.mm(adj, x)
            out = out + x
        out = out / (GCN_LAYERS + 1)
        return out[:self.n_users], out[self.n_users:]

    def encode_seq(self, seq):
        # seq: [B, MAX_SEQ_LEN], right padded with pad_id = n_items.
        pad = seq == self.pad_id
        pos = torch.arange(self.max_len, device=seq.device).unsqueeze(0)
        x = self.item_emb(seq) + self.pos_emb(pos)
        L = seq.size(1)
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1)
        x = self.seq_encoder(x, mask=causal, src_key_padding_mask=pad)
        idx = (~pad).sum(dim=1).clamp(min=1) - 1
        return x[torch.arange(seq.size(0), device=seq.device), idx]

    def content_scores(self, seq, candidates):
        # u_c = mean SBERT of real history items in seq; score = u_c^T W i_c
        seq_cpu = seq.detach().cpu().numpy()
        cand_cpu = candidates.detach().cpu().numpy()
        B, C = cand_cpu.shape
        u_c = np.zeros((B, 768), dtype=np.float32)
        for b in range(B):
            h = seq_cpu[b]
            h = h[h != self.pad_id]
            if len(h) > 0:
                u_c[b] = np.asarray(item_sbert[h], dtype=np.float32).mean(axis=0)
        i_c = np.asarray(item_sbert[cand_cpu.reshape(-1)], dtype=np.float32).reshape(B, C, 768)
        uc_t = F.normalize(self.content_proj(torch.from_numpy(u_c).to(seq.device)), dim=-1)
        ic_t = F.normalize(self.content_proj(torch.from_numpy(i_c).to(seq.device)), dim=-1)
        return (uc_t.unsqueeze(1) * ic_t).sum(-1)

    def score(self, u_idx, seq, candidates, u_g, i_g, user_recency_t):
        ug = u_g[u_idx]
        hs = self.encode_seq(seq)
        ic_g = i_g[candidates]
        ic_e = self.item_emb(candidates)
        s_graph = (ug.unsqueeze(1) * ic_g).sum(-1)
        s_seq = (hs.unsqueeze(1) * ic_e).sum(-1)
        s_content = self.content_scores(seq, candidates)
        def _z(t):
            return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True) + 1e-6)
        s_graph = _z(s_graph); s_seq = _z(s_seq); s_content = _z(s_content)
        hist_len = (seq != self.pad_id).sum(dim=1, keepdim=True).float() / max(1, self.max_len)
        r_u = user_recency_t[u_idx].unsqueeze(1)
        g = torch.softmax(self.gate(torch.cat([ug, hs, hist_len, r_u], dim=1)) / 2.0, dim=-1)
        tau = self.log_tau.exp().clamp(0.05, 1.0)
        return (g[:, 0:1] * s_graph + g[:, 1:2] * s_seq + g[:, 2:3] * s_content) / tau, g

def metrics_from_ranks(ranks):
    r = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in KS:
        hit = (r < k).astype(np.float64)
        out[f"HR@{k}"] = float(hit.mean())
        out[f"Recall@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float((hit / np.log2(r + 2)).mean())
    out["MRR"] = float((1.0 / (r + 1)).mean())
    out["n_eval_users"] = int(len(r))
    return out

@torch.no_grad()
def evaluate(model, users, pos, label):
    model.eval()
    u_g, i_g = model.propagate_graph(adj)
    i_e = model.item_emb.weight[:-1]
    ic_t = torch.empty((n_items, EMB_DIM), dtype=torch.float32, device=DEVICE)
    for i0 in range(0, n_items, 50_000):
        chunk = torch.from_numpy(np.asarray(item_sbert[i0:i0 + 50_000], dtype=np.float32)).to(DEVICE)
        ic_t[i0:i0 + 50_000] = F.normalize(model.content_proj(chunk), dim=-1)
    tau = model.log_tau.exp().clamp(0.05, 1.0)
    def _z(t):
        return (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True) + 1e-6)
    ranks = np.empty(len(users), dtype=np.int32)
    bs = 128
    for s in range(0, len(users), bs):
        bu = users[s:s + bs]
        bp = pos[s:s + bs]
        u = torch.from_numpy(bu).to(DEVICE)
        seq_np = np.stack([user_train_seq(int(uu)) for uu in bu])
        seq = torch.from_numpy(seq_np).to(DEVICE)
        ug = u_g[u]
        hs = model.encode_seq(seq)
        u_c = np.zeros((len(bu), 768), dtype=np.float32)
        for bi in range(len(bu)):
            h = seq_np[bi]; h = h[h != model.pad_id]
            if len(h) > 0:
                u_c[bi] = np.asarray(item_sbert[h], dtype=np.float32).mean(axis=0)
        uc = F.normalize(model.content_proj(torch.from_numpy(u_c).to(DEVICE)), dim=-1)
        s_graph = _z(ug @ i_g.T)
        s_seq = _z(hs @ i_e.T)
        s_content = _z(uc @ ic_t.T)
        hl = (seq != model.pad_id).sum(dim=1, keepdim=True).float() / max(1, MAX_SEQ_LEN)
        ru = user_recency_t[u].unsqueeze(1)
        g = torch.softmax(model.gate(torch.cat([ug, hs, hl, ru], dim=1)) / 2.0, dim=-1)
        if s == 0:
            log(f"  {label} branches: gate_mean={np.round(g.mean(0).cpu().numpy(), 3).tolist()} tau={float(tau):.3f}")
        scores = (g[:, 0:1] * s_graph + g[:, 1:2] * s_seq + g[:, 2:3] * s_content) / tau
        assert torch.isfinite(scores).all(), f"non-finite scores in {label} batch at user {s}"
        pos_scores = scores[torch.arange(len(bu), device=DEVICE), torch.from_numpy(bp).to(DEVICE)].clone()
        row_idx, col_idx = [], []
        for j, uu in enumerate(bu):
            st = int(h_starts[uu]); ct = int(h_counts[uu])
            hi = hist_i[st:st + ct]
            row_idx.append(np.full(len(hi), j, dtype=np.int32))
            col_idx.append(hi)
        if row_idx:
            scores[np.concatenate(row_idx), np.concatenate(col_idx)] = -1e9
        ranks[s:s + len(bu)] = (scores > pos_scores.unsqueeze(1)).sum(dim=1).cpu().numpy().astype(np.int32)
        del s_graph, s_seq, s_content, scores, pos_scores, row_idx, col_idx
        if len(users) > 10_000 and (s // bs) % 500 == 0:
            log(f"  {label} {s + len(bu):,}/{len(users):,}")
    m = metrics_from_ranks(ranks)
    log(f"  {label}: " + json.dumps({k: round(v, 5) for k, v in m.items()}))
    return m, ranks

model = HAGR(n_users, n_items, MAX_SEQ_LEN).to(DEVICE)
# Warm-start user_emb and item_emb from 64-d ALS factors if available
_als_u_hits = sorted(IN.rglob("als_user_factors_f16.npy")) or sorted(IN.rglob("als_user_factors_Books+Electronics.npy"))
_als_i_hits = sorted(IN.rglob("als_item_factors_f16.npy")) or sorted(IN.rglob("als_item_factors_Books+Electronics.npy"))
if _als_u_hits and _als_i_hits:
    _au = np.load(_als_u_hits[0]).astype(np.float32)
    _ai = np.load(_als_i_hits[0]).astype(np.float32)
    if _au.shape == (n_users, EMB_DIM) and _ai.shape == (n_items, EMB_DIM):
        _au = _au * (0.05 / max(float(_au.std()), 1e-6))
        _ai = _ai * (0.05 / max(float(_ai.std()), 1e-6))
        with torch.no_grad():
            model.user_emb.weight.copy_(torch.from_numpy(_au).to(DEVICE))
            model.item_emb.weight[:-1].copy_(torch.from_numpy(_ai).to(DEVICE))
        log(f"warm-started user_emb & item_emb from ALS {_au.shape}")
    del _au, _ai
n_params = sum(p.numel() for p in model.parameters())
log(f"STEP 6/7: HAGR params={n_params:,}")
user_recency_t = torch.tensor(user_recency, dtype=torch.float32, device=DEVICE)

# pre-flight: the sequence encoder must stay finite in BOTH train and eval mode
# (left padding used to make eval-mode TransformerEncoder return NaN on padded rows)
def _finite_check():
    seq = torch.full((3, MAX_SEQ_LEN), n_items, dtype=torch.long, device=DEVICE)
    seq[0, :3] = torch.tensor([1, 2, 3], device=DEVICE)
    seq[1, :1] = torch.tensor([4], device=DEVICE)
    seq[2, :] = torch.arange(1, MAX_SEQ_LEN + 1, device=DEVICE)
    for mode in (True, False):
        model.train(mode)
        with torch.no_grad():
            h = model.encode_seq(seq)
        assert torch.isfinite(h).all(), f"non-finite sequence embedding in train={mode}"
    model.train()
    log("pre-flight: sequence encoder finite in train+eval mode (short/long/right-padded sequences)")
_finite_check()
_emb_names = {"user_emb.weight", "item_emb.weight", "pos_emb.weight"}
opt = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if n in _emb_names], "weight_decay": 0.0},
    {"params": [p for n, p in model.named_parameters() if n not in _emb_names], "weight_decay": WEIGHT_DECAY},
], lr=LR)

# pre-flight 2: one real backward must reach every branch, otherwise the freeze we saw
# (val NDCG@10 identical over 3 epochs, test == popularity) comes back silently.
def _grad_check():
    n = 4
    b = torch.arange(n, device=DEVICE)
    ub = torch.from_numpy(users_train[b.cpu().numpy()].astype(np.int64)).to(DEVICE)
    tb = torch.from_numpy(targets_train[b.cpu().numpy()].astype(np.int64)).to(DEVICE)
    sb = torch.from_numpy(seqs_train[b.cpu().numpy()]).to(DEVICE)
    cand = torch.cat([tb.unsqueeze(1), torch.randint(0, n_items, (n, NEG_SIZE), device=DEVICE)], dim=1)
    u_g, i_g = model.propagate_graph(adj)
    logits, _ = model.score(ub, sb, cand, u_g, i_g, user_recency_t)
    loss = F.cross_entropy(logits, torch.zeros(n, dtype=torch.long, device=DEVICE))
    loss.backward()
    gn = {name: float(p.grad.norm()) for name, p in [
        ("user_emb", model.user_emb.weight), ("item_emb", model.item_emb.weight),
        ("gate", model.gate[0].weight), ("seq", model.seq_encoder.layers[0].linear1.weight)]}
    opt.zero_grad(set_to_none=True)
    log(f"pre-flight grads: loss={loss.detach().item():.4f} (uniform={math.log(NEG_SIZE + 1):.3f}) " +
        json.dumps({k: round(v, 6) for k, v in gn.items()}))
    assert all(v > 0 for v in gn.values()), f"dead branch at init: {gn}"
    assert torch.isfinite(loss), f"non-finite init loss {loss.detach().item():.3f}"
_grad_check()

best_val = -1.0; best_epoch = 0; best_state = None; val_history = []
log(f"STEP 7/7: train start epochs={EPOCHS} batch={BATCH_SIZE} accum={GRAD_ACCUM} neg={NEG_SIZE}")
for epoch in range(1, EPOCHS + 1):
    if epoch > 1:
        users_train, targets_train, seqs_train = sample_train_windows(rng)
    t_ep = time.time(); model.train()
    perm = rng.permutation(n_win)
    total_loss = 0.0; total_samples = 0
    group_loss = None; group_micro = 0; group_start = 0
    u_g = i_g = None
    n_groups = 0
    for s in range(0, n_win, BATCH_SIZE):
        if group_micro == 0:
            u_g, i_g = model.propagate_graph(adj)
            group_start = s
        b = perm[s:s + BATCH_SIZE]
        ub = torch.from_numpy(users_train[b].astype(np.int64)).to(DEVICE)
        tb = torch.from_numpy(targets_train[b].astype(np.int64)).to(DEVICE)
        sb = torch.from_numpy(seqs_train[b]).to(DEVICE)
        # sample 32 uniform negatives + 32 in-batch popularity-weighted hard negatives
        n_uni = NEG_SIZE // 2
        n_inb = NEG_SIZE - n_uni
        neg_np = np.empty((len(b), NEG_SIZE), dtype=np.int64)
        tb_np = targets_train[b].astype(np.int64)
        for bi, uval in enumerate(users_train[b].astype(np.int64)):
            st = int(starts[uval]); cnt = int(counts[uval])
            banned = set(i_sorted[st:st+cnt].tolist())
            banned.add(int(tb_np[bi]))
            got = []
            # in-batch hard negatives first
            inb_cand = rng.choice(tb_np, size=min(len(tb_np), n_inb * 2), replace=True)
            for x in inb_cand:
                x = int(x)
                if x not in banned:
                    banned.add(x); got.append(x)
                    if len(got) == n_inb: break
            while len(got) < NEG_SIZE:
                draw = rng.integers(0, n_items, size=(NEG_SIZE-len(got))*2)
                for x in draw:
                    x=int(x)
                    if x not in banned:
                        banned.add(x); got.append(x)
                        if len(got)==NEG_SIZE: break
            neg_np[bi] = got
        neg = torch.from_numpy(neg_np).to(DEVICE)
        cand = torch.cat([tb.unsqueeze(1), neg], dim=1)
        logits, g = model.score(ub, sb, cand, u_g, i_g, user_recency_t)
        ce = F.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=DEVICE))
        gate_ent = -(g * (g + 1e-8).log()).sum(dim=-1).mean()
        emb_reg = (model.user_emb(ub).pow(2).sum() + model.item_emb(cand).pow(2).mean(1).sum()) / len(b)
        loss = ce + EMB_REG * emb_reg - 0.05 * gate_ent
        group_loss = loss if group_loss is None else group_loss + loss
        group_micro += 1
        total_loss += float(ce.item()) * len(b); total_samples += len(b)
        is_last = (s + BATCH_SIZE >= n_win)
        if group_micro == GRAD_ACCUM or is_last:
            (group_loss / group_micro).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            n_groups += 1
            group_loss = None; group_micro = 0
            u_g = i_g = None
            if n_groups % 25 == 0:
                vram = f" vram_max={torch.cuda.max_memory_allocated()/1024**3:.2f}GB" if DEVICE == "cuda" else ""
                log(f"  epoch {epoch} step {n_groups} samples={total_samples:,}/{n_win:,} ce_loss={total_loss/max(1,total_samples):.4f} tau={float(model.log_tau.exp()):.3f} elapsed={time.time()-t_ep:.1f}s{vram}")
            if epoch == 1 and n_groups == 100:
                vram = f" vram_max={torch.cuda.max_memory_allocated()/1024**3:.2f}GB" if DEVICE == "cuda" else ""
                log(f"  [CHECK] first 100 opt steps ok elapsed={time.time()-t_ep:.1f}s{vram}")
    log(f"epoch {epoch}/{EPOCHS} done in {time.time()-t_ep:.1f}s mean_ce={total_loss/max(1,total_samples):.4f} opt_steps={n_groups}")
    if epoch == 1 and total_loss / max(1, total_samples) > math.log(NEG_SIZE + 1) - 0.1:
        raise RuntimeError(f"epoch-1 loss barely below uniform (ln({NEG_SIZE+1})={math.log(NEG_SIZE+1):.3f}): model is not learning, "
                           "check branch scale/gate")
    val_m, _ = evaluate(model, val_users, val_pos, f"val epoch {epoch}")
    val_history.append({"epoch": epoch, **val_m})
    score = val_m["NDCG@10"]
    if score > best_val:
        best_val = score; best_epoch = epoch
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  new best val NDCG@10={best_val:.4f} at epoch {epoch}")
    elif epoch - best_epoch >= PATIENCE:
        log(f"  early stop at epoch {epoch} (best epoch {best_epoch})")
        break
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# ---------- test once with best checkpoint ----------
assert best_state is not None
del opt
gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()
model.load_state_dict(best_state)
test_metrics, test_ranks = evaluate(model, test_users, test_pos, "TEST")
np.save(ART / "hagr_ranks_fullsplit_fullcatalog.npy", test_ranks)
torch.save({"model": model.state_dict(),
            "config": {"n_users": n_users, "n_items": n_items, "max_seq_len": MAX_SEQ_LEN,
                       "emb_dim": EMB_DIM, "gcn_layers": GCN_LAYERS, "sas_layers": SAS_LAYERS,
                       "sas_heads": SAS_HEADS}}, ART / "hagr_best.pt")

env = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "gpu": subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip() or "none",
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": (sp.__version__ if (sp:=sys.modules.get("scipy")) else "n/a"),
}
summary = {
    "model": "HAGR (LightGCN + SASRec + gated fusion)",
    "data": {"n_users": n_users, "n_items": n_items, "train_interactions": int(len(u_sorted)),
             "total_sliding_windows": int(total_windows), "train_windows_sampled": int(n_win),
             "val_users": int(len(val_users)), "test_users": int(len(test_users))},
    "graph_mapping": {
        "type": "undirected bipartite user-item graph over the train split only",
        "node_ids": f"user u -> u in [0, {n_users}); item i -> {n_users} + i in [{n_users}, {N_NODES}); padding id {n_items} is not a node",
        "n_nodes": int(N_NODES),
        "directed_edges": int(2 * len(u_sorted)),
        "edge_weight": "1 / sqrt(deg(u) * deg(i)) (symmetric LightGCN normalisation)",
        "propagation": f"E0=[user_emb; item_emb[:-1]]; E_l+1 = A_hat @ E_l for {GCN_LAYERS} layers; E* = mean(E0..E_{GCN_LAYERS})",
        "graph_branch_score": "s_graph = E*_user[u] . E*_item[candidate]",
        "content_branch": "s_content = norm(mean_sbert(history_u) W)^T norm(W sbert_i), history-only user profile",
        "gate_inputs": "[u_g, h_seq, hist_len_norm, recency_u]",
        "sequence_branch": f"last {MAX_SEQ_LEN} train items of u, right padded, {SAS_LAYERS}-layer causal Transformer, read-out at last real token",
        "fusion": "g = softmax(MLP([E*_user[u], h_seq, n_u, r_u])) in R^3; each of s_graph/s_seq/s_content is z-scored over the candidate set before weighted sum; final = (g1*s_graph + g2*s_seq + g3*s_content) / tau (learnable temperature, no unbounded item_bias)",
        "padding_fix": "right padding (left padding produced NaN in eval-mode TransformerEncoder for padded rows)",
    },
    "config": {"seed": SEED, "max_seq_len": MAX_SEQ_LEN, "emb_dim": EMB_DIM, "gcn_layers": GCN_LAYERS,
               "sas_layers": SAS_LAYERS, "sas_heads": SAS_HEADS, "dropout": DROPOUT, "lr": LR,
               "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
               "neg_size": NEG_SIZE, "epochs_max": EPOCHS, "patience": PATIENCE, "optimizer": "AdamW",
               "loss": "sampled softmax cross-entropy (1 positive + 100 uniform negatives, excluding interacted items)"},
    "params": int(n_params),
    "best_epoch": int(best_epoch),
    "best_val": val_history[best_epoch - 1] if best_epoch >= 1 else None,
    "val_history": val_history,
    "test_protocol": test_metrics,
    "protocol": "full test split, full-catalog ranking (no sampled negatives), history-masked; val 2000 users full-catalog",
    "environment": env,
    "elapsed_sec": round(time.time() - T0, 1),
}
(ART / "hagr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
log("STEP DONE: " + json.dumps({"best_epoch": best_epoch, "test": test_metrics, "elapsed_sec": round(time.time()-T0, 1)}))
