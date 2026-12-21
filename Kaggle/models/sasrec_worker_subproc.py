
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

CLAMP_VAL = 1e3
N_HEADS_DEFAULT = 1  # checkpoint hien tai train voi num_heads=1
DROPOUT = 0.2

def rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0

class SASRecBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model)
        )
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
        d_model = self.final_norm.normalized_shape[0]
        out = torch.zeros((bsz, d_model), device=device, dtype=torch.float32)
        diag = {"all_pad": int((seq_1based == 0).all(dim=1).sum().item()), "blk_nf": 0, "fin_nf": 0, "max_abs_h": 0.0}
        valid = (seq_1based != 0).any(dim=1)
        if not valid.any():
            return out, diag
        seq_v = seq_1based[valid]
        pos = torch.arange(l, device=device).unsqueeze(0).expand(seq_v.size(0), l)
        x = (self.item_emb(seq_v).float() + self.pos_emb(pos).float()).nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
        causal_f = torch.triu(torch.full((l, l), -1e4, device=device, dtype=torch.float32), diagonal=1)
        pad_mask = seq_v == 0
        all_masked = pad_mask.all(dim=1)
        if all_masked.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_masked, -1] = False
        with torch.amp.autocast("cuda", enabled=False):
            for blk in self.blocks:
                h = blk.norm1(x)
                attn_out, _ = blk.attn(h, h, h, attn_mask=causal_f, key_padding_mask=pad_mask, need_weights=False)
                if not torch.isfinite(attn_out).all():
                    diag["blk_nf"] += 1
                x = x + attn_out.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
                ffn_out = blk.ffn(blk.norm2(x))
                if not torch.isfinite(ffn_out).all():
                    diag["blk_nf"] += 1
                x = x + ffn_out.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
                if not torch.isfinite(x).all():
                    diag["blk_nf"] += 1
                    x = x.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
            x = self.final_norm(x)
            if not torch.isfinite(x).all():
                diag["fin_nf"] += 1
            x = x.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
        out[valid] = x[:, -1, :]
        diag["max_abs_h"] = float(out.abs().max().item()) if out.numel() else 0.0
        return out, diag

def build_seq_batch(flat, off, users, seq_len, num_items):
    out = np.zeros((len(users), seq_len), dtype=np.int64)
    for i, u in enumerate(users):
        s, e = int(off[u]), int(off[u + 1])
        if e > s:
            take = flat[s:e][-seq_len:]
            take = np.where((take > 0) & (take <= num_items), take, 0)
            out[i, -len(take):] = take
    return out

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-items", type=int, required=True)
    ap.add_argument("--eval-neg", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-heads", type=int, default=N_HEADS_DEFAULT)
    args = ap.parse_args()

    tmp = Path(args.tmp_dir)
    shard_dir = tmp / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    step_log = tmp / f"step_r{args.rank}.log"

    def log(msg):
        line = f"[r{args.rank} {args.split} +{time.time()-t0:6.1f}s RSS={rss_mb():6.0f}MB] {msg}"
        print(line, flush=True)
        with open(step_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    log("STEP 1: init cuda & load checkpoint")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt))) if isinstance(ckpt, dict) else ckpt
    vocab_plus_pad, d_model = sd["item_emb.weight"].shape
    seq_len = sd["pos_emb.weight"].shape[0]
    n_layers = sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".norm1.weight"))
    model = SASRecExact(vocab_plus_pad - 1, seq_len, d_model, args.n_heads, n_layers, DROPOUT)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    free_v, tot_v = torch.cuda.mem_get_info(0) if torch.cuda.is_available() else (0, 0)
    log(f"STEP 1 DONE: items={vocab_plus_pad-1} d={d_model} heads={args.n_heads} L={seq_len} vram_free={free_v/1e9:.2f}/{tot_v/1e9:.2f}GB")

    log("STEP 2: mmap arrays & slice shard")
    eval_users = np.load(tmp / "eval_users.npy", mmap_mode="r")
    gts_0 = np.load(tmp / "gts.npy", mmap_mode="r")
    flat_hist = np.load(tmp / "flat.npy", mmap_mode="r")
    off_hist = np.load(tmp / "off.npy", mmap_mode="r")
    seen_off = np.load(tmp / "seen_off.npy", mmap_mode="r")
    seen_flat = np.load(tmp / "seen_flat.npy", mmap_mode="r")
    idx_all = np.load(tmp / "idx.npy")

    my_pos = np.arange(args.rank, len(idx_all), args.world_size)
    my_idx = idx_all[my_pos]
    total_batches = (len(my_idx) + args.batch_size - 1) // args.batch_size
    log(f"STEP 2 DONE: shard_users={len(my_idx)}/{len(idx_all)} batches={total_batches}")

    log("STEP 3: allocate ranks_out & scores_memmap")
    ranks_out = np.empty(len(my_idx), dtype=np.float32)
    scores_mm = np.lib.format.open_memmap(
        shard_dir / f"scores_r{args.rank}.npy", mode="w+", dtype=np.float16, shape=(len(my_idx), args.eval_neg + 1)
    )
    log("STEP 3 DONE: memmap ready")

    rng = np.random.default_rng(args.seed + args.rank * 100_003)
    stats = {"zero_std": 0, "nan_score_rows": 0, "finite_count": 0, "margin_sum": 0.0,
             "shuffle_mismatch": 0, "all_pad": 0, "blk_nf": 0, "fin_nf": 0, "max_abs_h": 0.0,
             "gt_in_seq_masked": 0}

    log("STEP 4: inference loop start")
    with torch.inference_mode():
        for b_idx, start in enumerate(range(0, len(my_idx), args.batch_size)):
            sub = my_idx[start:start + args.batch_size]
            u_b = np.asarray(eval_users[sub], dtype=np.int64)
            g_b = np.asarray(gts_0[sub], dtype=np.int32)

            cands = rng.integers(0, args.num_items, size=(len(sub), args.eval_neg + 1), dtype=np.int32)
            cands[:, 0] = g_b
            for r_i, orig_i in enumerate(sub):
                ss, se = int(seen_off[orig_i]), int(seen_off[orig_i + 1])
                forbidden = set(int(x) for x in seen_flat[ss:se]) if se > ss else set()
                gt = int(g_b[r_i])
                seen_local = {gt}
                row = cands[r_i, 1:]
                for c_i in range(args.eval_neg):
                    val = int(row[c_i])
                    while val == gt or val in forbidden or val in seen_local:
                        val = int(rng.integers(0, args.num_items))
                    row[c_i] = val
                    seen_local.add(val)

            seq_t = torch.from_numpy(build_seq_batch(flat_hist, off_hist, u_b, seq_len, args.num_items)).to(device)
            # guard: khong de ground-truth item xuat hien trong history
            gt_t = torch.from_numpy(g_b.astype(np.int64)).to(device).unsqueeze(1) + 1
            leaked = (seq_t == gt_t).sum().item()
            if leaked:
                seq_t = torch.where(seq_t == gt_t, torch.zeros_like(seq_t), seq_t)
                stats["gt_in_seq_masked"] = stats.get("gt_in_seq_masked", 0) + int(leaked)
            c_t = torch.from_numpy(cands).to(device=device, dtype=torch.long)

            h_last, bdiag = model.forward_seq_safe(seq_t)
            for k in ("all_pad", "blk_nf", "fin_nf"):
                stats[k] += bdiag[k]
            stats["max_abs_h"] = max(stats["max_abs_h"], bdiag["max_abs_h"])

            c_emb = model.item_emb(c_t + 1).float().nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL)
            scores = torch.einsum("bd,bkd->bk", h_last, c_emb)
            stats["zero_std"] += int((scores.std(dim=1) < 1e-6).sum().item())
            row_finite = torch.isfinite(scores).all(dim=1)
            stats["nan_score_rows"] += int((~row_finite).sum().item())

            scores_clean = scores.nan_to_num(0.0, CLAMP_VAL, -CLAMP_VAL).clamp(-CLAMP_VAL, CLAMP_VAL)
            scores_mm[start:start + len(sub)] = scores_clean.cpu().numpy().astype(np.float16)

            stats["margin_sum"] += float((scores_clean[:, 0] - scores_clean[:, 1:].mean(dim=1)).sum().item())
            stats["finite_count"] += int(scores_clean.size(0))

            r_orig = (scores_clean[:, 1:] > scores_clean[:, :1]).sum(dim=1).cpu().numpy()
            perm = torch.argsort(torch.rand_like(scores_clean), dim=1)
            sf_shuf = torch.gather(scores_clean, 1, perm)
            gt_pos = (perm == 0).nonzero(as_tuple=False)[:, 1]
            r_shuf = (sf_shuf > sf_shuf.gather(1, gt_pos.unsqueeze(1))).sum(dim=1).cpu().numpy()
            stats["shuffle_mismatch"] += int((r_orig != r_shuf).sum())
            ranks_out[start:start + len(sub)] = r_orig

            if (b_idx % args.log_every == 0) or (b_idx + 1 == total_batches):
                log(
                    f"batch {b_idx+1}/{total_batches} | blk_nf={stats['blk_nf']} "
                    f"fin_nf={stats['fin_nf']} max_h={stats['max_abs_h']:.1f}"
                )

    log("STEP 5: flush memmap & save shards")
    scores_mm.flush()
    np.save(shard_dir / f"ranks_r{args.rank}.npy", ranks_out)
    (shard_dir / f"diag_r{args.rank}.json").write_text(json.dumps(stats))
    log("STEP 5 DONE")

if __name__ == "__main__":
    main()
