"""Cham lai SASRec test bang model/split cua notebook train (sach, khong co gt trong history)."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parents[2]
NPZ = BASE / "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz"
CKPT = BASE / "Kaggle/outputs/best_sasrec_Books_Electronics_1plus100_full.pt"
OUT = BASE / "Kaggle/outputs"


class SASRecBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask, key_padding_mask):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class SASRec(nn.Module):
    def __init__(self, num_items, d_model=64, seq_len=50, num_blocks=2, num_heads=1, dropout=0.2):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(d_model, num_heads, dropout) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(d_model)

    def encode_sequence(self, seq_input):
        bsz, cur_len = seq_input.shape
        pos = torch.arange(cur_len).unsqueeze(0).expand(bsz, cur_len)
        x = self.emb_drop(self.item_emb(seq_input) + self.pos_emb(pos))
        causal_mask = torch.triu(torch.ones(cur_len, cur_len, dtype=torch.bool), diagonal=1)
        pad_mask = seq_input == 0
        for blk in self.blocks:
            x = blk(x, attn_mask=causal_mask, key_padding_mask=pad_mask)
        return self.final_norm(x)

    def score_candidates(self, seq_input, candidates):
        user_state = self.encode_sequence(seq_input)[:, -1, :]
        cand_emb = self.item_emb(candidates)
        return torch.bmm(cand_emb, user_state.unsqueeze(-1)).squeeze(-1)

    def forward(self, mode, seq_input, candidates=None):
        if mode != "score":
            raise ValueError(mode)
        return self.score_candidates(seq_input, candidates)


def main():
    t0 = time.time()
    z = np.load(NPZ)
    num_items = int(z["num_items"][0])
    tr_flat, tr_off = z["tr_flat"], z["tr_off"]
    va_flat, va_off = z["va_flat"], z["va_off"]
    te_flat, te_off = z["te_flat"], z["te_off"]
    users = z["eval_users"]
    n = len(users)
    print(f"users={n:,} num_items={num_items:,}", flush=True)

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    print("checkpoint cfg:", json.dumps({k: cfg[k] for k in ("domains", "seq_len", "d_model", "num_blocks", "num_heads", "dropout", "eval_seed")}), flush=True)
    print("checkpoint test_metrics:", json.dumps(ck["test_metrics"], indent=2), flush=True)

    model = SASRec(num_items, cfg["d_model"], cfg["seq_len"], cfg["num_blocks"], cfg["num_heads"], cfg["dropout"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    cand_path = OUT / "sasrec_clean_test_cands_i32.npy"
    gt_path = OUT / "sasrec_clean_test_gts_i32.npy"
    score_path = OUT / "sasrec_clean_test_scores_fp16.npy"

    cands = np.lib.format.open_memmap(cand_path, mode="w+", dtype=np.int32, shape=(n, 101))
    gts = np.empty(n, dtype=np.int32)
    rng = np.random.default_rng(int(cfg["eval_seed"]) + 1)
    neg = 100
    extra = 24
    CH = 50_000
    for start in range(0, n, CH):
        end = min(n, start + CH)
        m = end - start
        pool = rng.integers(1, num_items + 1, size=(m, neg + extra), dtype=np.int64)
        for i in range(m):
            u = int(users[start + i])
            gt = int(te_flat[int(te_off[u + 1]) - 1])
            gts[start + i] = gt
            seen = set(map(int, tr_flat[tr_off[u]:tr_off[u + 1]]))
            seen |= set(map(int, va_flat[va_off[u]:va_off[u + 1]]))
            seen |= set(map(int, te_flat[te_off[u]:te_off[u + 1] - 1]))
            picked = []
            local = set()
            for x in pool[i]:
                xi = int(x)
                if xi != gt and xi != 0 and xi not in seen and xi not in local:
                    picked.append(xi)
                    local.add(xi)
                    if len(picked) == neg:
                        break
            while len(picked) < neg:
                fb = rng.integers(1, num_items + 1, size=neg * 2, dtype=np.int64)
                for x in fb:
                    xi = int(x)
                    if xi != gt and xi != 0 and xi not in seen and xi not in local:
                        picked.append(xi)
                        local.add(xi)
                        if len(picked) == neg:
                            break
            cands[start + i, 0] = gt
            cands[start + i, 1:] = np.asarray(picked, dtype=np.int32)
        cands.flush()
        print(f"cands {end:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)
    np.save(gt_path, gts)

    scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float16, shape=(n, 101))
    seq_len = int(cfg["seq_len"])
    B = 2048
    ks = (5, 10, 20)
    sums = {k: {"hit": 0.0, "ndcg": 0.0, "mrr": 0.0} for k in ks}
    gt_check = 0
    for start in range(0, n, B):
        end = min(n, start + B)
        sub = users[start:end]
        seq = np.zeros((len(sub), seq_len), dtype=np.int64)
        for j, u in enumerate(sub):
            h1 = np.asarray(tr_flat[tr_off[u]:tr_off[u + 1]])
            h2 = np.asarray(va_flat[va_off[u]:va_off[u + 1]])
            hist = np.concatenate([h1, h2])[-seq_len:]
            seq[j, -len(hist):] = hist
            if gts[start + j] in set(map(int, hist)):
                gt_check += 1
        seq_t = torch.from_numpy(seq)
        cand_t = torch.from_numpy(np.asarray(cands[start:end], dtype=np.int64))
        with torch.inference_mode():
            sc = model("score", seq_t, candidates=cand_t)
        scores[start:end] = sc.numpy().astype(np.float16)

        gt_t = torch.from_numpy(gts[start:end].astype(np.int64)).unsqueeze(1)
        topk = torch.topk(sc, k=max(ks), dim=-1, largest=True, sorted=True)[1]
        top_items = torch.gather(cand_t, dim=-1, index=topk)
        for k in ks:
            hits = top_items[:, :k] == gt_t
            hit = hits.any(dim=-1).float()
            rank = hits.int().argmax(dim=-1).float() + 1.0
            sums[k]["hit"] += float(hit.sum())
            sums[k]["ndcg"] += float(torch.where(hit > 0, 1.0 / torch.log2(rank + 1.0), torch.zeros_like(hit)).sum())
            sums[k]["mrr"] += float(torch.where(hit > 0, 1.0 / rank, torch.zeros_like(hit)).sum())
        if (start // B) % 100 == 0:
            print(f"score {end:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)

    scores.flush()
    out = {"n": n, "gt_in_history": gt_check, "metrics": {}}
    for k in ks:
        out["metrics"][f"HR@{k}"] = sums[k]["hit"] / n
        out["metrics"][f"NDCG@{k}"] = sums[k]["ndcg"] / n
        out["metrics"][f"MRR@{k}"] = sums[k]["mrr"] / n
    print(json.dumps(out, indent=2), flush=True)
    print("checkpoint:", json.dumps(ck["test_metrics"], indent=2), flush=True)
    with open(OUT / "sasrec_clean_check.json", "w") as f:
        json.dump({"regenerated": out, "checkpoint": ck["test_metrics"]}, f, indent=2)


if __name__ == "__main__":
    main()
