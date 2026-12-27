"""
Benchmark BPR-MF on CLEAN fixed 1+100 candidates (comparable with ALS/SASRec/Listwise).
- Uses clean prepped npz mapping (same item_idx/user space as clean candidates).
- Does NOT use the old bpr_best_Books+Electronics.pt (that checkpoint used a different internal id mapping).

Inputs to mount on Kaggle:
- prepped npz: /kaggle/input/<prepped-dataset>/prepped_Books_Electronics_m0.npz
- clean candidates/scores dir: /kaggle/input/<clean-outputs-dataset>/
  needs: sasrec_clean_test_cands_i32.npy, sasrec_clean_val_cands_i32.npy
"""

import json, time, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

# ---- config ----
OUT_DIR = Path('/kaggle/working')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _find(name, roots=('/kaggle/input', '/home/clyde/DATN')):
    for root in roots:
        for p in Path(root).rglob(name):
            return p
    raise FileNotFoundError(name)


PREPPED_NPZ = Path('/kaggle/input/data-prep/prepped_Books_Electronics_m0.npz')
if not PREPPED_NPZ.exists():
    PREPPED_NPZ = _find('prepped_Books_Electronics_m0.npz')

CANDS_TEST = Path('/kaggle/input/clean-outputs/sasrec_clean_test_cands_i32.npy')
CANDS_VAL = Path('/kaggle/input/clean-outputs/sasrec_clean_val_cands_i32.npy')
if not CANDS_TEST.exists():
    CANDS_TEST = _find('sasrec_clean_test_cands_i32.npy')
if not CANDS_VAL.exists():
    CANDS_VAL = _find('sasrec_clean_val_cands_i32.npy')

SEED = 42
FACTORS = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 10
BATCH = 65536
N_VAL_SAMPLE = 20000  # speed; set None for full val
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, factors):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, factors)
        self.item_emb = nn.Embedding(n_items + 1, factors, padding_idx=0)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        nn.init.normal_(self.user_emb.weight, 0, 0.01)
        nn.init.normal_(self.item_emb.weight, 0, 0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, u, items):
        ue = self.user_emb(u)
        ie = self.item_emb(items)
        ib = self.item_bias(items).squeeze(-1)
        return (ue.unsqueeze(1) * ie).sum(-1) + ib

    def bpr_loss(self, u, pos, neg):
        ue = self.user_emb(u)
        pe = self.item_emb(pos); ne = self.item_emb(neg)
        pb = self.item_bias(pos).squeeze(-1); nb = self.item_bias(neg).squeeze(-1)
        return -torch.log(torch.sigmoid((ue * pe).sum(-1) + pb - ((ue * ne).sum(-1) + nb)) + 1e-8).mean()


@torch.no_grad()
def eval_fixed(model, users, cands, label='test', batch=8192, save_to=None):
    model.eval()
    n = len(users)
    acc = {k: 0.0 for k in ['hit@5', 'hit@10', 'hit@20', 'ndcg@5', 'ndcg@10', 'ndcg@20', 'mrr']}
    saved = [] if save_to else None
    for s in range(0, n, batch):
        e = min(n, s + batch)
        u = torch.as_tensor(users[s:e], dtype=torch.long, device=DEVICE)
        c = torch.as_tensor(np.asarray(cands[s:e], dtype=np.int64), dtype=torch.long, device=DEVICE)
        sc = model.score(u, c).detach().cpu().numpy().astype(np.float32)
        if saved is not None:
            saved.append(sc.astype(np.float16))
        ranks = (sc[:, 1:] > sc[:, :1]).sum(axis=1)
        for k in [5, 10, 20]:
            hit = (ranks < k)
            acc[f'hit@{k}'] += float(hit.sum())
            acc[f'ndcg@{k}'] += float(((1.0 / np.log2(ranks + 2.0)) * hit).sum())
        acc['mrr'] += float((1.0 / (ranks + 1.0)).sum())
        if s % (batch * 200) == 0:
            log(f'  {label} {e}/{n}')
    if saved is not None:
        np.save(OUT_DIR / save_to, np.concatenate(saved, axis=0))
    out = {k: acc[k] / n for k in acc}
    out['n'] = int(n)
    return out


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    log(f'device={DEVICE}')
    log('load npz')
    z = np.load(PREPPED_NPZ)
    num_items = int(z['num_items'][0])
    eval_users = z['eval_users']
    n_users = int(eval_users.max()) + 1
    tr_flat, tr_off = z['tr_flat'], z['tr_off']

    u_list, i_list = [], []
    for ui in range(len(eval_users)):
        s, e = tr_off[ui], tr_off[ui + 1]
        items = tr_flat[s:e]
        if len(items) == 0:
            continue
        u_list.append(np.full(len(items), ui, dtype=np.int32))
        i_list.append(items.astype(np.int32))
    train_u = np.concatenate(u_list); train_i = np.concatenate(i_list)
    del u_list, i_list; gc.collect()
    log(f'train rows={len(train_u):,} users={n_users:,} items={num_items:,}')

    test_cands = np.load(CANDS_TEST, mmap_mode='r')
    val_cands = np.load(CANDS_VAL, mmap_mode='r')
    log(f'test_cands={test_cands.shape} val_cands={val_cands.shape}')

    model = BPRMF(n_users, num_items, FACTORS).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)

    best = {'ndcg@10': -1, 'epoch': 0}
    history = []
    val_users_all = np.arange(n_users, dtype=np.int32)
    val_sel = np.random.default_rng(SEED + 1).choice(len(val_users_all), min(N_VAL_SAMPLE, len(val_users_all)), replace=False)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(train_u))
        total = 0.0; nb = 0; t0 = time.time()
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            u = train_u[idx]; pos = train_i[idx]
            neg = rng.integers(1, num_items + 1, size=len(idx), dtype=np.int32)
            mask = neg == pos
            while mask.any():
                neg[mask] = rng.integers(1, num_items + 1, size=mask.sum(), dtype=np.int32)
                mask = neg == pos
            loss = model.bpr_loss(torch.as_tensor(u, dtype=torch.long, device=DEVICE),
                                  torch.as_tensor(pos, dtype=torch.long, device=DEVICE),
                                  torch.as_tensor(neg, dtype=torch.long, device=DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); nb += 1
            if nb % 200 == 0:
                log(f'epoch {epoch} batch {nb} avg_loss={total/nb:.4f}')
        log(f'epoch {epoch} done loss={total/max(1,nb):.4f} time={time.time()-t0:.1f}s')
        val_m = eval_fixed(model, val_users_all[val_sel], val_cands[val_sel], label=f'val@{epoch}', batch=8192)
        log('val@{} '.format(epoch) + ' '.join(f"{k}={val_m[k]:.4f}" for k in ['hit@5','ndcg@5','hit@10','ndcg@10','hit@20','ndcg@20','mrr']))
        history.append({'epoch': epoch, 'loss': total / max(1, nb), **val_m})
        if val_m['ndcg@10'] > best['ndcg@10']:
            best = {'ndcg@10': val_m['ndcg@10'], 'hit@10': val_m['hit@10'], 'epoch': epoch}
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, OUT_DIR / 'bpr_clean_compat.pt')
            log('saved best')

    log('load best for full test')
    state = torch.load(OUT_DIR / 'bpr_clean_compat.pt', map_location=DEVICE)
    model.load_state_dict(state)
    users = np.arange(n_users, dtype=np.int32)
    val_full = eval_fixed(model, users, val_cands, label='val_full', batch=8192, save_to='bpr_clean_val_scores_fp16.npy')
    out = eval_fixed(model, users, test_cands, label='test_full', batch=8192, save_to='bpr_clean_test_scores_fp16.npy')
    out['val_full'] = val_full
    out['best_val'] = best
    out['history'] = history
    out['protocol'] = '1+100 fixed clean candidates, full test users'
    out['note'] = 'BPR-MF retrained on clean prepped npz mapping for fair comparison. Not the original Kaggle/bpr checkpoint (different internal id mapping).'
    (OUT_DIR / 'bpr_clean_benchmark.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))
    log('done')


if __name__ == '__main__':
    main()
