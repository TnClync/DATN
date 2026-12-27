"""Clean SBERT 930,677-item encoder + 1+100 evaluator (Books + Electronics).

1. Reconstructs the exact 1-based item_idx mapping (1..930,677) from data-prep parquet
   matching prepped_Books_Electronics_m0.npz (Books first, then Electronics, factorize sort=False).
2. Reads product text from nguynteo/mateea (meta_text.parquet + fallback title/desc),
   maps cleanly to item_idx 1..930,677, and logs exact coverage per domain.
3. Encodes all matched items with sentence-transformers/all-MiniLM-L6-v2 (384-dim, L2-norm, fp16)
   across 2x T4 GPUs when available.
4. Generates the exact clean 1+100 candidate matrices (seed 2027) for val and test
   (matching clean-rerank-2gpu-als-sasrec.ipynb), checks col0 == te[-1],
   scores SBERT cosine similarity, and saves fp16 score matrices for fusion.
5. Reports standalone SBERT metrics (HR@5/10/20, NDCG@5/10/20, MRR) + bootstrap CI95 (2000).
"""
import gc
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")

SEED = 42
CAND_SEED = 2027
NEG = 100
DIM = 384
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DOMAINS = ("Books", "Electronics")

def ensure_pkg(pkg):
    try:
        __import__(pkg)
    except Exception:
        log(f"installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure_pkg("sentence_transformers")
from sentence_transformers import SentenceTransformer  # noqa: E402


def find_file(name):
    hits = list(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under {INPUT}")
    return hits[0]


def find_meta_text_dir():
    for p in INPUT.rglob("meta_text.parquet"):
        return p
    raise FileNotFoundError("Could not find meta_text.parquet under /kaggle/input")


def find_data_prep_root():
    for p in INPUT.rglob("split_metadata.json"):
        cand = p.parent
        if (cand / "Books" / "train.parquet").exists() and (cand / "Electronics" / "train.parquet").exists():
            return cand
    for p in INPUT.rglob("Books/train.parquet"):
        cand = p.parent.parent
        if (cand / "Electronics" / "train.parquet").exists():
            return cand
    raise FileNotFoundError("Could not find 5core_prepped Books/Electronics parquets")


def build_exact_item_map(prep_root):
    """Build exact 1-based item_idx mapping (Books 1..743625, Electronics 743626..930677)."""
    log(f"building exact item_idx map from {prep_root}")
    item_map = {}  # (domain, asin) -> item_idx (1-based)
    domain_counts = {}
    i_off = 0
    for domain in DOMAINS:
        parts = []
        for sp in ("train", "val", "test"):
            parts.append(pd.read_parquet(prep_root / domain / f"{sp}.parquet", columns=["asin"]))
        raw = pd.concat(parts, ignore_index=True)["asin"].astype(str)
        codes, uniques = pd.factorize(raw, sort=False)
        n_i = len(uniques)
        for local_i, asin in enumerate(uniques):
            item_map[(domain, str(asin))] = i_off + local_i + 1  # 1-based (0 = padding)
        domain_counts[domain] = {"count": int(n_i), "start_idx": int(i_off + 1), "end_idx": int(i_off + n_i)}
        log(f"  {domain}: {n_i:,} items -> idx [{i_off + 1}, {i_off + n_i}]")
        i_off += n_i
        del parts, raw, codes, uniques
        gc.collect()
    log(f"total mapped items: {i_off:,}")
    return item_map, i_off, domain_counts


def load_meta_texts(meta_dir, item_map, num_items):
    """Load product texts from nguynteo/mateea meta_text.parquet and align to item_idx 1..num_items."""
    log(f"reading meta_text from {meta_dir}")
    parquet_files = sorted([p for p in meta_dir.rglob("*.parquet") if not p.name.startswith(".")])
    if not parquet_files and meta_dir.is_file():
        parquet_files = [meta_dir]
    log(f"found {len(parquet_files)} parquet shards")

    # Inspect schema from first shard
    sample = pd.read_parquet(parquet_files[0])
    cols = list(sample.columns)
    log(f"meta_text columns: {cols} | sample row keys={len(cols)}")
    log(f"sample row 0: { {k: str(v)[:100] for k, v in sample.iloc[0].to_dict().items()} }")
    del sample

    # Pick key and text columns dynamically
    asin_col = next((c for c in cols if c.lower() in ("asin", "item_id", "product_id")), None)
    item_key_col = next((c for c in cols if c.lower() == "item_key"), None)
    domain_col = next((c for c in cols if c.lower() in ("domain", "category")), None)
    text_col = next(
        (c for c in cols if c.lower() in ("meta_text", "product_text", "text", "combined_text", "content")),
        None,
    )
    fallback_cols = [c for c in cols if c.lower() in ("title", "brand", "description", "feature", "categories")]
    log(f"selected asin_col={asin_col} item_key_col={item_key_col} domain_col={domain_col} text_col={text_col} fallback={fallback_cols}")

    texts = [""] * (num_items + 1)  # 0 = padding
    matched = np.zeros(num_items + 1, dtype=bool)
    read_cols = list({c for c in [asin_col, item_key_col, domain_col, text_col] + fallback_cols if c})

    # Pre-build fallback asin -> list of idx in case domain column is missing
    asin_only_map = {}
    if not domain_col and not item_key_col:
        for (dom, a), idx in item_map.items():
            asin_only_map.setdefault(a, []).append(idx)

    total_rows = 0
    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=read_cols)
        total_rows += len(df)
        if text_col:
            t_series = df[text_col].fillna("").astype(str)
        else:
            t_series = df[fallback_cols[0]].fillna("").astype(str)
            for fc in fallback_cols[1:]:
                t_series = t_series + " " + df[fc].fillna("").astype(str)

        if item_key_col:
            keys = df[item_key_col].astype(str).tolist()
            vals = t_series.tolist()
            for k, txt in zip(keys, vals):
                if "::" in k:
                    dom, a = k.split("::", 1)
                    idx = item_map.get((dom, a))
                else:
                    idx = None
                if idx and txt.strip():
                    texts[idx] = txt.strip()[:512]
                    matched[idx] = True
        elif domain_col and asin_col:
            doms = df[domain_col].astype(str).tolist()
            asins = df[asin_col].astype(str).tolist()
            vals = t_series.tolist()
            for dom, a, txt in zip(doms, asins, vals):
                idx = item_map.get((dom, a))
                if idx and txt.strip():
                    texts[idx] = txt.strip()[:512]
                    matched[idx] = True
        elif asin_col:
            asins = df[asin_col].astype(str).tolist()
            vals = t_series.tolist()
            for a, txt in zip(asins, vals):
                idxs = asin_only_map.get(a)
                if idxs and txt.strip():
                    t_clean = txt.strip()[:512]
                    for idx in idxs:
                        texts[idx] = t_clean
                        matched[idx] = True
        del df, t_series
        gc.collect()

    log(f"scanned {total_rows:,} meta_text rows; matched {int(matched.sum()):,}/{num_items:,} ({matched[1:].mean():.2%})")
    return texts, matched


def encode_items_2gpu(texts, matched, num_items):
    emb = np.zeros((num_items + 1, DIM), dtype=np.float16)
    idxs = np.flatnonzero(matched[1:]) + 1
    log(f"encoding {len(idxs):,} items with {MODEL_NAME} (n_gpu={torch.cuda.device_count()})")
    t0 = time.time()

    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        mid = len(idxs) // 2
        shards = [(0, idxs[:mid]), (1, idxs[mid:])]
    else:
        shards = [(0, idxs)]

    def worker(gpu_id, shard_idxs):
        dev = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
        m = SentenceTransformer(MODEL_NAME, device=dev)
        m.max_seq_length = 128
        bs = 1024 if torch.cuda.is_available() else 128
        chunk = 50000
        for s in range(0, len(shard_idxs), chunk):
            e = min(len(shard_idxs), s + chunk)
            sub_idx = shard_idxs[s:e]
            sub_txt = [texts[i] for i in sub_idx]
            vec = m.encode(
                sub_txt,
                batch_size=bs,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            emb[sub_idx] = vec.astype(np.float16)
            log(f"  [gpu{gpu_id}] {e:,}/{len(shard_idxs):,} ({time.time() - t0:.1f}s)")

    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        futs = [ex.submit(worker, g, si) for g, si in shards]
        for f in futs:
            f.result()

    log(f"encoding finished in {time.time() - t0:.1f}s")
    return emb


def make_candidates(users_arr, gts_arr, hist_exclude_fn, num_items, seed, neg=100, extra=24):
    n = len(users_arr)
    out = np.empty((n, neg + 1), dtype=np.int32)
    rng = np.random.default_rng(seed)
    CH = 50000
    for start in range(0, n, CH):
        end = min(n, start + CH)
        m = end - start
        pool = rng.integers(1, num_items + 1, size=(m, neg + extra), dtype=np.int64)
        for i in range(m):
            u = int(users_arr[start + i])
            gt = int(gts_arr[start + i])
            excl = hist_exclude_fn(u)
            excl_set = set(int(x) for x in excl)
            excl_set.add(gt)
            out[start + i, 0] = gt
            k = 1
            for cand in pool[i]:
                c = int(cand)
                if c not in excl_set:
                    out[start + i, k] = c
                    k += 1
                    if k > neg:
                        break
            while k <= neg:
                c = int(rng.integers(1, num_items + 1))
                if c not in excl_set:
                    out[start + i, k] = c
                    k += 1
    return out


def score_sbert(emb_f16, users_arr, hist_fn, cands_arr, label, bs=4096):
    """Mean L2-normalized history embedding dot candidate embedding (cosine proxy)."""
    n = len(users_arr)
    out = np.empty((n, cands_arr.shape[1]), dtype=np.float16)
    t0 = time.time()
    for s in range(0, n, bs):
        e = min(n, s + bs)
        prof = np.zeros((e - s, DIM), dtype=np.float32)
        for j, u in enumerate(users_arr[s:e]):
            h = np.asarray(hist_fn(int(u)), dtype=np.int64)
            h = h[h > 0]
            if len(h) > 0:
                hv = emb_f16[h].astype(np.float32)
                mean_v = hv.mean(axis=0)
                norm = np.linalg.norm(mean_v)
                if norm > 1e-6:
                    prof[j] = mean_v / norm
        c = np.asarray(cands_arr[s:e], dtype=np.int64)
        cv = emb_f16[c].astype(np.float32)  # [B, 101, 384]
        sc = np.einsum("bd,bkd->bk", prof, cv)
        out[s:e] = sc.astype(np.float16)
        if s % (bs * 100) == 0:
            log(f"  [{label}] scored {e:,}/{n:,} ({time.time() - t0:.1f}s)")
    return out


def metrics_from_scores(scores_f16):
    n = scores_f16.shape[0]
    ranks = np.empty(n, dtype=np.int16)
    for s in range(0, n, 100000):
        e = min(n, s + 100000)
        sc = np.nan_to_num(np.asarray(scores_f16[s:e], dtype=np.float32))
        ranks[s:e] = (sc[:, 1:] > sc[:, :1]).sum(axis=1).astype(np.int16)
    rf = ranks.astype(np.float64)
    out = {"n": int(n)}
    for k in (5, 10, 20):
        hit = rf < k
        out[f"hit@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float(((1.0 / np.log2(rf + 2.0)) * hit).mean())
    out["mrr"] = float((1.0 / (rf + 1.0)).mean())
    # Bootstrap CI95 (2000 resamples)
    rng = np.random.default_rng(2026)
    hr = (ranks < 10).astype(np.float32)
    nd = (hr / np.log2(ranks.astype(np.float32) + 2.0)).astype(np.float32)
    B = 2000
    bh, bn = np.empty(B), np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        bh[i] = hr[idx].mean()
        bn[i] = nd[idx].mean()
    out["hit@10_ci95"] = [float(x) for x in np.quantile(bh, [0.025, 0.975])]
    out["ndcg@10_ci95"] = [float(x) for x in np.quantile(bn, [0.025, 0.975])]
    return out


def main():
    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()} n_gpu={torch.cuda.device_count()}")
    npz_path = find_file("prepped_Books_Electronics_m0.npz")
    log(f"loading {npz_path}")
    z = np.load(npz_path)
    num_items = int(z["num_items"][0])
    eval_users = z["eval_users"]
    tr_flat, tr_off = z["tr_flat"], z["tr_off"]
    va_flat, va_off = z["va_flat"], z["va_off"]
    te_flat, te_off = z["te_flat"], z["te_off"]
    log(f"npz num_items={num_items:,} eval_users={len(eval_users):,}")

    prep_root = find_data_prep_root()
    item_map, mapped_n, domain_counts = build_exact_item_map(prep_root)
    assert mapped_n == num_items, f"Item count mismatch: mapped={mapped_n} vs npz={num_items}"

    meta_dir = find_meta_text_dir()
    texts, matched = load_meta_texts(meta_dir, item_map, num_items)
    coverage = {
        "model": MODEL_NAME,
        "dim": DIM,
        "num_items": int(num_items),
        "total_matched": int(matched[1:].sum()),
        "total_coverage": float(matched[1:].mean()),
        "per_domain": {},
    }
    for dom, info in domain_counts.items():
        s, e = info["start_idx"], info["end_idx"]
        cov = float(matched[s : e + 1].mean())
        cnt = int(matched[s : e + 1].sum())
        coverage["per_domain"][dom] = {"matched": cnt, "total": info["count"], "coverage": cov}
        log(f"coverage {dom}: {cnt:,}/{info['count']:,} ({cov:.2%})")
    (OUT / "sbert_clean_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    # Save space/time if mapping failed catastrophically
    if coverage["total_coverage"] < 0.10:
        log("ERROR: coverage < 10% — stopping before wasting GPU time. Check meta_text schema above.")
        return

    emb = encode_items_2gpu(texts, matched, num_items)
    np.save(OUT / "sbert_clean_item_emb_fp16.npy", emb)
    del texts
    gc.collect()

    # Build clean 1+100 candidates (exact same seed 2027 logic)
    val_gts = np.array([int(va_flat[va_off[u + 1] - 1]) for u in eval_users], dtype=np.int32)
    test_gts = np.array([int(te_flat[te_off[u + 1] - 1]) for u in eval_users], dtype=np.int32)

    val_hist_excl = lambda u: np.concatenate([tr_flat[tr_off[u] : tr_off[u + 1]], va_flat[va_off[u] : va_off[u + 1] - 1]])
    test_hist_excl = lambda u: np.concatenate([
        tr_flat[tr_off[u] : tr_off[u + 1]],
        va_flat[va_off[u] : va_off[u + 1]],
        te_flat[te_off[u] : te_off[u + 1] - 1],
    ])
    val_hist = lambda u: tr_flat[tr_off[u] : tr_off[u + 1]]
    test_hist = lambda u: np.concatenate([tr_flat[tr_off[u] : tr_off[u + 1]], va_flat[va_off[u] : va_off[u + 1]]])

    log("generating clean val candidates (seed 2027)...")
    val_cands = make_candidates(eval_users, val_gts, val_hist_excl, num_items, seed=CAND_SEED, neg=NEG)
    val_scores = score_sbert(emb, eval_users, val_hist, val_cands, "val")
    np.save(OUT / "sbert_clean_val_scores_fp16.npy", val_scores)
    del val_cands
    gc.collect()

    log("generating clean test candidates (seed 2027)...")
    test_cands = make_candidates(eval_users, test_gts, test_hist_excl, num_items, seed=CAND_SEED, neg=NEG)
    assert np.all(test_cands[:, 0] == test_gts), "test_cands col0 != test_gts!"
    test_scores = score_sbert(emb, eval_users, test_hist, test_cands, "test")
    np.save(OUT / "sbert_clean_test_scores_fp16.npy", test_scores)
    del test_cands
    gc.collect()

    log("evaluating standalone SBERT on clean val & test...")
    report = {
        "coverage": coverage,
        "val_sbert": metrics_from_scores(val_scores),
        "test_sbert": metrics_from_scores(test_scores),
        "note": "Exact clean 1+100 (seed 2027), aligned item_idx 1..930677 from data-prep.",
    }
    (OUT / "sbert_clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
