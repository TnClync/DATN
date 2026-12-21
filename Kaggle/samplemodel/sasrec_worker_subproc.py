
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

CLAMP_VAL, N_HEADS, DROPOUT = 1e3, 2, 0.2

class SASRecBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.drop = nn.Dropout(dropout)

class SASRecExact(nn.Module):
    def __init__(self, num_items, seq_len=50, d_model=64, n_heads=2, n_layers=2, dropout=0.2):
        super().__init__()
        self.seq_len = seq_len
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward_seq_safe(self, seq_1based):
        bsz, l = seq_1based.shape
        device = seq_1based.device
        out = torch.zeros((bsz, self.final_norm.normalized_shape[0]), device=device, dtype=torch.float32)
        valid = (seq_1based != 0).any(dim=1)
        if not valid.any():
            return out
        seq_v = seq_1based[valid]
        pos = torch.arange(l, device=device).unsqueeze(0).expand(seq_v.size(0), l)
        x = (self.item_emb(seq_v).float() + self.pos_emb(pos).float()).nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
        causal_f = torch.triu(torch.full((l, l), -1e4, device=device, dtype=torch.float32), diagonal=1)
        pad_mask = seq_v == 0
        all_m = pad_mask.all(dim=1)
        if all_m.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_m, -1] = False
        with torch.amp.autocast("cuda", enabled=False):
            for blk in self.blocks:
                h = blk.norm1(x)
                attn_out, _ = blk.attn(h, h, h, attn_mask=causal_f, key_padding_mask=pad_mask, need_weights=False)
                x = x + attn_out.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
                x = x + blk.ffn(blk.norm2(x)).nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
            x = self.final_norm(x).nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
        out[valid] = x[:, -1, :]
        return out

def strip_module_prefix(sd):
    if any(k.startswith("module.") for k in sd):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd

def build_seq(flat, off, users, seq_len, num_items):
    out = np.zeros((len(users), seq_len), dtype=np.int64)
    for i, u in enumerate(users):
        s, e = int(off[u]), int(off[u + 1])
        if e > s:
            t = flat[s:e][-seq_len:]
            take = np.where((t > 0) & (t <= num_items), t, 0)
            out[i, -len(take):] = take
    return out

def sample_negatives_bounded(rng, num_items, eval_neg, gt, forbidden, max_tries=256):
    seen_l = {gt}
    out = np.empty(eval_neg, dtype=np.int32)
    for c_i in range(eval_neg):
        val = int(rng.integers(0, num_items))
        tries = 0
        while (val in seen_l or val in forbidden) and tries < max_tries:
            val = int(rng.integers(0, num_items))
            tries += 1
        out[c_i] = val
        seen_l.add(val)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int); ap.add_argument("--world-size", type=int)
    ap.add_argument("--tmp-dir"); ap.add_argument("--ckpt")
    ap.add_argument("--num-items", type=int); ap.add_argument("--eval-neg", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tmp, shard_dir = Path(args.tmp_dir), Path(args.tmp_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt))) if isinstance(ckpt, dict) else ckpt
    sd = strip_module_prefix(sd)
    vp, d_model = sd["item_emb.weight"].shape
    seq_len = sd["pos_emb.weight"].shape[0]
    n_layers = sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".norm1.weight"))
    model = SASRecExact(vp - 1, seq_len, d_model, N_HEADS, n_layers, DROPOUT)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    eval_users = np.load(tmp / "eval_users.npy", mmap_mode="r")
    gts_0 = np.load(tmp / "gts.npy", mmap_mode="r")
    flat_h, off_h = np.load(tmp / "flat.npy", mmap_mode="r"), np.load(tmp / "off.npy", mmap_mode="r")
    seen_off, seen_flat = np.load(tmp / "seen_off.npy", mmap_mode="r"), np.load(tmp / "seen_flat.npy", mmap_mode="r")
    idx_all = np.load(tmp / "idx.npy")
    my_idx = idx_all[np.arange(args.rank, len(idx_all), args.world_size)]

    ranks_out = np.empty(len(my_idx), dtype=np.float32)
    scores_mm = np.lib.format.open_memmap(shard_dir / f"scores_r{args.rank}.npy", mode="w+", dtype=np.float16, shape=(len(my_idx), args.eval_neg + 1))
    rng = np.random.default_rng(args.seed + args.rank * 100_003)

    with torch.inference_mode():
        for start in range(0, len(my_idx), args.batch_size):
            sub = my_idx[start:start + args.batch_size]
            u_b = np.asarray(eval_users[sub], dtype=np.int64)
            g_b = np.clip(np.asarray(gts_0[sub], dtype=np.int32), 0, args.num_items - 1)
            cands = np.empty((len(sub), args.eval_neg + 1), dtype=np.int32)
            cands[:, 0] = g_b
            for r_i, orig_i in enumerate(sub):
                ss, se = int(seen_off[orig_i]), int(seen_off[orig_i + 1])
                forbidden = set(int(x) for x in seen_flat[ss:se]) if se > ss else set()
                cands[r_i, 1:] = sample_negatives_bounded(rng, args.num_items, args.eval_neg, int(g_b[r_i]), forbidden)
            h = model.forward_seq_safe(torch.from_numpy(build_seq(flat_h, off_h, u_b, seq_len, args.num_items)).to(device))
            item_ids = torch.clamp(torch.from_numpy(cands).to(device=device, dtype=torch.long) + 1, 0, vp - 1)
            c_emb = model.item_emb(item_ids).float().nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL)
            sc = torch.einsum("bd,bkd->bk", h, c_emb).nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
            scores_mm[start:start + len(sub)] = sc.cpu().numpy().astype(np.float16)
            ranks_out[start:start + len(sub)] = (sc[:, 1:] > sc[:, :1]).sum(dim=1).cpu().numpy()
    scores_mm.flush()
    np.save(shard_dir / f"ranks_r{args.rank}.npy", ranks_out)

if __name__ == "__main__":
    main()
