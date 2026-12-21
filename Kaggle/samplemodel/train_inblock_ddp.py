import os, sys
from pathlib import Path
import numpy as np
import torch, torch.distributed as dist, torch.nn as nn, torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

ALS_U = Path("/kaggle/working/als_implicit_cpu/als_user_factors_aligned.npy")
ALS_I = Path("/kaggle/working/als_implicit_cpu/als_item_factors_aligned.npy")
NPZ_PATH = Path("/kaggle/input/models/nguynteo/sact/pytorch/default/1/cache_prepped/prepped_Books_Electronics_m0.npz")
OUT_DIR = Path("/kaggle/working/sasrec_inblock_ablation"); OUT_DIR.mkdir(parents=True, exist_ok=True)
SEQ_LEN, D_MODEL, N_HEADS, N_BLOCKS, DROPOUT = 50, 64, 2, 2, 0.2
EPOCHS, BATCH_SIZE_PER_GPU, LR, SEED = 20, 1024, 2e-4, 2026
PATIENCE, MIN_DELTA = 4, 1e-3

class SeqDS(Dataset):
    def __init__(self, tr_flat, tr_off, n_users, n_items, shift, rank):
        self.tr_flat, self.tr_off, self.n_items, self.shift = tr_flat, tr_off, n_items, shift
        self.users = np.arange(n_users, dtype=np.int64)
        self.rng = np.random.default_rng(SEED + 1000 * rank)
    def __len__(self): return len(self.users)
    def get_hist(self, u):
        h = np.asarray(self.tr_flat[int(self.tr_off[u]):int(self.tr_off[u+1])], dtype=np.int64)
        h = h + 1 if self.shift == 1 else h
        return h[(h > 0) & (h <= self.n_items)]
    def __getitem__(self, idx):
        u = int(self.users[idx]); h = self.get_hist(u)
        seq = np.zeros(SEQ_LEN, np.int64); pos = np.zeros(SEQ_LEN, np.int64); neg = np.zeros(SEQ_LEN, np.int64)
        if len(h) >= 2:
            sr, pr = h[-SEQ_LEN-1:-1], h[-SEQ_LEN:]; L = min(len(sr), len(pr))
            seq[-L:], pos[-L:] = sr[-L:], pr[-L:]
            neg[-L:] = self.rng.integers(1, self.n_items + 1, size=L, dtype=np.int64)
        return u, seq, pos, neg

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
        return self.norm_out(x)

def main():
    rank, lrank, ws = int(os.environ.get("RANK",0)), int(os.environ.get("LOCAL_RANK",0)), int(os.environ.get("WORLD_SIZE",1))
    if ws > 1: dist.init_process_group("nccl")
    try:
        torch.cuda.set_device(lrank); dev = torch.device(f"cuda:{lrank}"); is_main = rank == 0
        z = np.load(NPZ_PATH, allow_pickle=False)
        tr_flat, tr_off = z["tr_flat"], z["tr_off"]
        n_users = len(tr_off) - 1; shift = 1 if int(tr_flat.min()) == 0 else 0
        n_items = int(np.asarray(z["num_items"]).reshape(-1)[0])
        u_np = np.nan_to_num(np.asarray(np.load(ALS_U, mmap_mode="r"), dtype=np.float32), nan=0.0)
        ds = SeqDS(tr_flat, tr_off, n_users, n_items, shift, rank)
        samp = DistributedSampler(ds, ws, rank, shuffle=True, seed=SEED) if ws > 1 else None
        ld = DataLoader(ds, BATCH_SIZE_PER_GPU, sampler=samp, shuffle=(samp is None), num_workers=2, pin_memory=True, drop_last=True)
        bm = InBlockSASRec(n_items, u_np.shape[1], u_np).to(dev)
        m = DDP(bm, device_ids=[lrank], output_device=lrank) if ws > 1 else bm
        rm = m.module if isinstance(m, DDP) else m
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
        amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        sc = torch.amp.GradScaler("cuda", enabled=(amp_dt==torch.float16))
        best_loss, no_improve = float("inf"), 0
        for ep in range(1, EPOCHS+1):
            if samp: samp.set_epoch(ep)
            m.train(); ls = 0.0
            it = tqdm(ld, desc=f"inblock ep{ep}", file=sys.stdout) if is_main else ld
            for u, seq, pos, neg in it:
                u, seq, pos, neg = u.to(dev), seq.to(dev), pos.to(dev), neg.to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    h = rm.forward_seq(u, seq); e = rm.item_emb
                    pl, nl = (h*e(pos)).sum(-1), (h*e(neg)).sum(-1); mk = (pos>0).float()
                    loss = ((F.binary_cross_entropy_with_logits(pl, torch.ones_like(pl), reduction="none") + F.binary_cross_entropy_with_logits(nl, torch.zeros_like(nl), reduction="none"))*mk).sum()/mk.sum().clamp_min(1.0)
                if sc.is_enabled(): sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); sc.step(opt); sc.update()
                else: loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                ls += float(loss.detach())
            stop_flag = torch.zeros(1, device=dev, dtype=torch.int32)
            if is_main:
                avg_loss = ls / max(1, len(ld))
                print(f"ep={ep} loss={avg_loss:.4f}", flush=True)
                ckpt_obj = {"epoch": ep, "loss": avg_loss, "model_state_dict": rm.state_dict()}
                torch.save(ckpt_obj, OUT_DIR / "inblock_sasrec_last.pt")
                if avg_loss < best_loss - MIN_DELTA:
                    best_loss = avg_loss; no_improve = 0
                    torch.save(ckpt_obj, OUT_DIR / "inblock_sasrec_best.pt")
                else:
                    no_improve += 1
                    if no_improve >= PATIENCE:
                        stop_flag[0] = 1
            if ws > 1:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if is_main: print(f"Early stopping at epoch {ep} (best_loss={best_loss:.4f})", flush=True)
                break
    finally:
        if ws > 1 and dist.is_initialized(): dist.destroy_process_group()
if __name__ == "__main__": main()
