
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

SEQ_LEN, D_MODEL, N_HEADS, N_BLOCKS, DROPOUT = 50, 64, 2, 2, 0.2

class InBlock(nn.Module):
    def __init__(self, d, nh, da, drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.drop1 = nn.Dropout(drop); self.als_proj = nn.Linear(da, d, bias=False)
        self.gate_proj = nn.Linear(d * 2, d); nn.init.constant_(self.gate_proj.bias, -2.0)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d*4), nn.GELU(), nn.Dropout(drop), nn.Linear(d*4, d), nn.Dropout(drop))
    def forward(self, x, als_ctx, causal, pad_mask):
        h = self.norm1(x)
        with torch.amp.autocast("cuda", enabled=False):
            ao, _ = self.attn(h.float(), h.float(), h.float(), attn_mask=causal.float(), key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop1(ao.to(x.dtype))
        ctx = self.als_proj(als_ctx).unsqueeze(1).expand_as(x)
        x = x + torch.sigmoid(self.gate_proj(torch.cat([x, ctx], dim=-1))) * ctx
        return x + self.ffn(self.norm2(x))

class InBlockSASRec(nn.Module):
    def __init__(self, n_items, da, u_np):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, D_MODEL, padding_idx=0)
        self.pos_emb = nn.Embedding(SEQ_LEN, D_MODEL); self.drop = nn.Dropout(DROPOUT)
        self.als_u = torch.from_numpy(u_np.astype(np.float32)).pin_memory()
        self.blocks = nn.ModuleList([InBlock(D_MODEL, N_HEADS, da, DROPOUT) for _ in range(N_BLOCKS)])
        self.norm_out = nn.LayerNorm(D_MODEL)
        self.register_buffer("causal", torch.triu(torch.full((SEQ_LEN, SEQ_LEN), -1e4), diagonal=1))
    def forward_seq(self, u, seq):
        B, L = seq.shape; dev = seq.device
        x = self.drop(self.item_emb(seq) + self.pos_emb(torch.arange(L, device=dev).unsqueeze(0).expand(B, L)))
        pm = seq == 0; am = pm.all(1)
        if am.any(): pm = pm.clone(); pm[am, -1] = False
        actx = self.als_u[u.clamp(0, len(self.als_u)-1).cpu()].to(dev, non_blocking=True)
        for b in self.blocks: x = b(x, actx, self.causal[:L, :L], pm)
        return self.norm_out(x)[:, -1, :]

def sample_neg(rng, n_items, k, gt, forbidden):
    seen = {gt}; out = np.empty(k, dtype=np.int32)
    for i in range(k):
        v = int(rng.integers(0, n_items)); t = 0
        while (v in seen or v in forbidden) and t < 256:
            v = int(rng.integers(0, n_items)); t += 1
        out[i] = v; seen.add(v)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int); ap.add_argument("--world-size", type=int)
    ap.add_argument("--tmp-dir"); ap.add_argument("--ckpt"); ap.add_argument("--als-u")
    ap.add_argument("--num-items", type=int); ap.add_argument("--eval-neg", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    tmp, sdir = Path(args.tmp_dir), Path(args.tmp_dir) / "shards"; sdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    u_np = np.nan_to_num(np.asarray(np.load(args.als_u, mmap_mode="r"), dtype=np.float32), nan=0.0)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    model = InBlockSASRec(args.num_items, u_np.shape[1], u_np)
    model.load_state_dict(sd, strict=True); model.to(dev).eval()

    users = np.load(tmp / "eval_users.npy", mmap_mode="r")
    gts = np.load(tmp / "gts.npy", mmap_mode="r")
    flat, off = np.load(tmp / "flat.npy", mmap_mode="r"), np.load(tmp / "off.npy", mmap_mode="r")
    seen_off, seen_flat = np.load(tmp / "seen_off.npy", mmap_mode="r"), np.load(tmp / "seen_flat.npy", mmap_mode="r")
    idx_all = np.load(tmp / "idx.npy")
    my_idx = idx_all[np.arange(args.rank, len(idx_all), args.world_size)]
    ranks = np.empty(len(my_idx), dtype=np.float32)
    rng = np.random.default_rng(args.seed + args.rank * 100_003)
    bs = 1024
    with torch.inference_mode():
        for s in range(0, len(my_idx), bs):
            sub = my_idx[s:s+bs]
            u_b = np.asarray(users[sub], dtype=np.int64)
            g_b = np.clip(np.asarray(gts[sub], dtype=np.int32), 0, args.num_items - 1)
            cands = np.empty((len(sub), args.eval_neg + 1), dtype=np.int32); cands[:, 0] = g_b
            seqs = np.zeros((len(sub), SEQ_LEN), dtype=np.int64)
            for i, orig in enumerate(sub):
                ss, se = int(seen_off[orig]), int(seen_off[orig + 1])
                fset = set(int(x) for x in seen_flat[ss:se]) if se > ss else set()
                cands[i, 1:] = sample_neg(rng, args.num_items, args.eval_neg, int(g_b[i]), fset)
                u = int(users[orig]); h = flat[int(off[u]):int(off[u+1])][-SEQ_LEN:]
                h = np.where((h > 0) & (h <= args.num_items), h, 0)
                if len(h): seqs[i, -len(h):] = h
            h = model.forward_seq(torch.from_numpy(u_b).to(dev), torch.from_numpy(seqs).to(dev))
            c_emb = model.item_emb(torch.clamp(torch.from_numpy(cands).to(dev, dtype=torch.long) + 1, 0, args.num_items)).float()
            sc = torch.einsum("bd,bkd->bk", h, c_emb)
            ranks[s:s+len(sub)] = (sc[:, 1:] > sc[:, :1]).sum(dim=1).cpu().numpy()
    np.save(sdir / f"ranks_r{args.rank}.npy", ranks)
if __name__ == "__main__": main()
