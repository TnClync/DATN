"""Hybrid Listwise MLP 10ep: SASRec + ALS + BPR (12 features), fit full val -> test 1 lan."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parents[2]
O = BASE / 'Kaggle/outputs'
z = np.load(BASE / 'Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz')
users = z['eval_users']
tr_off, va_off = z['tr_off'], z['va_off']
hist = np.array([int(tr_off[u + 1] - tr_off[u]) + int(va_off[u + 1] - va_off[u]) for u in users], dtype=np.int32)

# mmap to avoid loading ~6GB float32 into RAM; cast per batch in feats()
VAL = {k: np.load(O / f'{k}_clean_val_scores_fp16.npy', mmap_mode='r') for k in ('sasrec', 'als', 'bpr')}
TEST = {k: np.load(O / f'{k}_clean_test_scores_fp16.npy', mmap_mode='r') for k in ('sasrec', 'als', 'bpr')}
KS = (5, 10, 20)
SEED, B = 42, 2000
rng = np.random.default_rng(2026)


def norm_rows(x, mode):
    if mode == 'zscore':
        return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)
    if mode == 'rank':
        return np.argsort(np.argsort(x, axis=1), axis=1).astype(np.float32) / max(1, x.shape[1] - 1)
    if mode == 'rrf60':
        return 1.0 / (61.0 + np.argsort(np.argsort(-x, axis=1), axis=1).astype(np.float32))
    raise ValueError(mode)


def feats(scores, h_len):
    s, a, b = (np.nan_to_num(np.asarray(scores[k], dtype=np.float32)) for k in ('sasrec', 'als', 'bpr'))
    cols = []
    for x in (s, a, b):
        cols += [norm_rows(x, 'zscore')[..., None], norm_rows(x, 'rank')[..., None], norm_rows(x, 'rrf60')[..., None]]
    sr, ar = norm_rows(s, 'rank'), norm_rows(a, 'rank')
    cols += [(sr - ar)[..., None], (sr * ar)[..., None],
             np.broadcast_to(np.log1p(np.maximum(h_len, 0))[:, None, None].astype(np.float32), s.shape + (1,))]
    return np.concatenate(cols, axis=-1)


def rank_metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    out = {'n': int(len(ranks))}
    for k in KS:
        hit = ranks < k
        out[f'hit@{k}'] = float(hit.mean())
        out[f'ndcg@{k}'] = float(((1.0 / np.log2(ranks + 2.0)) * hit).mean())
    out['mrr'] = float((1.0 / (ranks + 1.0)).mean())
    return out


def bootstrap(ranks):
    hr = (ranks < 10).astype(np.float32)
    nd = (hr / np.log2(ranks.astype(np.float32) + 2.0)).astype(np.float32)
    bh, bn = np.empty(B), np.empty(B)
    n = len(ranks)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        bh[i], bn[i] = hr[idx].mean(), nd[idx].mean()
    return {'hit@10_ci95': [float(x) for x in np.quantile(bh, [0.025, 0.975])],
            'ndcg@10_ci95': [float(x) for x in np.quantile(bn, [0.025, 0.975])]}


def main():
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(12, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = VAL['sasrec'].shape[0]
    idx = np.arange(n)
    # shortcut: VAL_LIMIT samples val for quick signal checks; unset for the final full-val fit
    if 'VAL_LIMIT' in __import__('os').environ:
        idx = np.random.default_rng(SEED).choice(n, size=min(n, int(__import__('os').environ['VAL_LIMIT'])), replace=False)
        n = len(idx)
    targets = torch.zeros(512, device=dev, dtype=torch.long)
    for ep in range(1, 11):
        np.random.default_rng(SEED + ep).shuffle(idx)
        model.train()
        for s in range(0, n, 512):
            sub = idx[s:s + 512]
            x = torch.from_numpy(feats({k: VAL[k][sub] for k in VAL}, hist[sub])).to(dev)
            loss = F.cross_entropy(model(x).squeeze(-1), targets[:len(sub)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print('hybrid ep', ep, flush=True)
    torch.save(model.state_dict(), O / 'listwise_mlp_bpr_10ep_clean.pt')

    model.eval()
    ranks = np.empty(TEST['sasrec'].shape[0], dtype=np.int16)
    with torch.inference_mode():
        for s in range(0, len(ranks), 8192):
            e = min(len(ranks), s + 8192)
            x = torch.from_numpy(feats({k: TEST[k][s:e] for k in TEST}, hist[s:e])).to(dev)
            sc = model(x).squeeze(-1).cpu().numpy()
            ranks[s:e] = (sc[:, 1:] > sc[:, :1]).sum(1).astype(np.int16)
    m = rank_metrics(ranks)
    m.update(bootstrap(ranks))
    m['features'] = ['sasrec_z', 'als_z', 'bpr_z', 'sasrec_rank', 'als_rank', 'bpr_rank',
                     'sasrec_rrf60', 'als_rrf60', 'bpr_rrf60', 'gap_sr_ar', 'prod_sr_ar', 'log1p_hist']
    out = json.dumps(m, indent=2)
    (O / 'hybrid_bpr_clean_report.json').write_text(out, encoding='utf-8')
    Path('/tmp/hybrid_bpr_clean_report.json').write_text(out, encoding='utf-8')
    print(out, flush=True)


if __name__ == '__main__':
    main()
