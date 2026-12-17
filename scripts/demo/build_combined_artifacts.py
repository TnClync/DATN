"""Build the demo artifact tree from the 5-core combined Kaggle outputs.

Run inside the demo image (has pandas/pyarrow/torch):
    docker run --rm -i -v "$PWD:/workspace" -v ~/Downloads/datn_models:/models \
        -w /workspace datn-datn-demo:latest python scripts/demo/build_combined_artifacts.py

Only combined model outputs are copied. Old artifacts/ is never read.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(os.environ.get("DATN_ROOT", "/workspace"))
SRC = Path(os.environ.get("DATN_MODELS", "/models"))
OUT = Path(os.environ.get("DATN_ARTIFACTS_DIR", str(ROOT / "artifacts_combined")))
PREPPED = ROOT / "New Data" / "5core_prepped" / "5core_prepped"
DOMAINS = ("Books", "Electronics")
SPLITS = ("train", "val", "test")
N_USERS = 2_575_910
N_ITEMS = 930_677


def log(msg: str) -> None:
    print(f"[build_combined] {msg}", flush=True)


def save_factors(name: str, uf: np.ndarray, itf: np.ndarray) -> None:
    uf = np.asarray(uf, dtype=np.float16)
    itf = np.asarray(itf, dtype=np.float16)
    assert uf.shape == (N_USERS, 64), (name, uf.shape)
    assert itf.shape == (N_ITEMS, 64), (name, itf.shape)
    np.save(OUT / "factors" / f"{name}_user_factors_f16.npy", uf)
    np.save(OUT / "factors" / f"{name}_item_factors_f16.npy", itf)
    log(f"{name}: user={uf.shape} item={itf.shape}")


def build_factors() -> None:
    (OUT / "factors").mkdir(parents=True, exist_ok=True)

    als_u = np.load(SRC / "als" / "als_user_factors_Books+Electronics.npy")
    als_i = np.load(SRC / "als" / "als_item_factors_Books+Electronics.npy")
    save_factors("als", als_u, als_i)

    bpr = torch.load(SRC / "bpr" / "bpr_best_Books+Electronics.pt", map_location="cpu")
    save_factors("bpr", bpr["user_emb.weight"].numpy(), bpr["item_emb.weight"].numpy())

    lg = torch.load(SRC / "lightgcn" / "artifacts" / "lightgcn" / "lightgcn.pt", map_location="cpu")
    emb = lg["emb.weight"].numpy()
    assert emb.shape == (N_USERS + N_ITEMS, 64), emb.shape
    save_factors("graph", emb[:N_USERS], emb[N_USERS:])

    # Combined mapping is a plain global factorize index -> identity lookup.
    ids_u = np.arange(N_USERS, dtype=np.int64)
    ids_i = np.arange(N_ITEMS, dtype=np.int64)
    for name in ("als", "bpr"):
        np.save(OUT / "factors" / f"{name}_user_ids.npy", ids_u)
        np.save(OUT / "factors" / f"{name}_item_ids.npy", ids_i)
    log("identity user/item id maps written")


def build_sbert() -> None:
    d = OUT / "sbert"
    d.mkdir(parents=True, exist_ok=True)
    src = SRC / "sbert" / "sbert_item_embeddings_f16.npy"
    arr = np.load(src, mmap_mode="r")
    assert arr.shape == (N_ITEMS, 768) and arr.dtype == np.float16, (arr.shape, arr.dtype)
    dst = d / "sbert_item_embeddings_f16.npy"
    # Copy, not symlink: the demo container must not depend on /models being mounted.
    if dst.is_symlink() or not dst.exists():
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copyfile(src, dst)
    # src/models/sbert.py prefers this name; keep both pointing at the same bytes.
    for alias_name in ("sbert_item_emb_f16.npy", "sbert_item_embeddings_768_f16.npy"):
        alias = d / alias_name
        if alias.is_symlink() or alias.exists():
            alias.unlink()
        alias.symlink_to(dst.name)
    log(f"sbert linked: {arr.shape} {arr.dtype}")


def _text(value: object, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def build_item_metadata() -> None:
    df = pd.read_parquet(
        SRC / "extract_content" / "item_content_text.parquet",
        columns=["item_idx", "domain", "asin", "meta_text"],
    )
    assert len(df) == N_ITEMS
    db = OUT / "item_metadata.db"
    if db.exists():
        db.unlink()
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE items (item_idx INTEGER PRIMARY KEY, asin TEXT, title TEXT, "
            "brand TEXT, category TEXT, price TEXT, description TEXT, feature TEXT, "
            "also_buy TEXT, also_view TEXT, metadata_source TEXT, product_text TEXT, "
            "image_url TEXT, in_stock INTEGER, domain TEXT)"
        )
        rows = []
        for r in df.itertuples(index=False):
            text = _text(r.meta_text, 900)
            rows.append((
                int(r.item_idx), str(r.asin), text[:140], str(r.domain), str(r.domain),
                "", text, "", "", "", "finaldata (Spark)", text, "", 1, str(r.domain),
            ))
            if len(rows) >= 50_000:
                conn.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                rows.clear()
        if rows:
            conn.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == N_ITEMS
    log(f"item_metadata.db: {N_ITEMS:,} rows")


def build_user_mapping() -> dict[str, dict[str, int]]:
    """Factorize per domain, then offset (same order as the Kaggle mapping)."""
    user_map: dict[str, dict[str, int]] = {}
    next_idx = 0
    for domain in DOMAINS:
        domain_map: dict[str, int] = {}
        for split in SPLITS:
            path = PREPPED / domain / f"{split}.parquet"
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=500_000, columns=["reviewerID"]):
                for s in batch.column(0).to_pylist():
                    if s not in domain_map:
                        domain_map[s] = len(domain_map)
        user_map[domain] = {rid: next_idx + code for rid, code in domain_map.items()}
        next_idx += len(domain_map)
        log(f"users {domain}: {len(domain_map):,} (cumulative {next_idx:,})")
    assert next_idx == N_USERS, next_idx
    return user_map


def build_history(user_map: dict[str, dict[str, int]]) -> None:
    imap_df = pd.read_parquet(
        SRC / "extract_content" / "item_index_map.parquet",
        columns=["domain", "asin", "item_idx"],
    )
    item_map: dict[tuple[str, str], int] = {
        (str(d), str(a)): int(i) for d, a, i in imap_df.itertuples(index=False)
    }
    assert len(item_map) == N_ITEMS

    u_chunks: list[np.ndarray] = []
    i_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []
    for domain in DOMAINS:
        pf = pq.ParquetFile(PREPPED / domain / "train.parquet")
        for batch in pf.iter_batches(
            batch_size=500_000, columns=["reviewerID", "asin", "unixReviewTime"]
        ):
            reviewers = batch.column(0).to_pylist()
            asins = batch.column(1).to_pylist()
            n = len(reviewers)
            dmap = user_map[domain]
            u_chunks.append(np.fromiter((dmap[s] for s in reviewers), dtype=np.int32, count=n))
            i_chunks.append(
                np.fromiter((item_map[(domain, a)] for a in asins), dtype=np.int32, count=n)
            )
            t_chunks.append(batch.column(2).to_numpy(zero_copy_only=False).astype(np.int64))
        log(f"history rows {domain}: {sum(len(c) for c in u_chunks):,}")

    u = np.concatenate(u_chunks)
    i = np.concatenate(i_chunks)
    t = np.concatenate(t_chunks).astype(np.int32)
    del u_chunks, i_chunks, t_chunks
    # u asc, time desc (recent first) without making a full -t copy.
    order = np.lexsort((np.subtract(0, t, dtype=np.int32), u))
    del t
    u = u[order]
    i = i[order]
    del order

    db = OUT / "user_history.db"
    if db.exists():
        db.unlink()
    with sqlite3.connect(str(db)) as conn:
        conn.execute("CREATE TABLE history (user_idx INTEGER PRIMARY KEY, items BLOB)")
        buf: list[tuple[int, bytes]] = []
        start = 0
        n = len(u)
        while start < n:
            uid = int(u[start])
            end = start + 1
            while end < n and u[end] == uid:
                end += 1
            seen: set[int] = set()
            items: list[int] = []
            for j in range(start, end):
                it = int(i[j])
                if it in seen:
                    continue
                seen.add(it)
                items.append(it)
                if len(items) >= 20:
                    break
            buf.append((uid, np.array(items, dtype=np.int32).tobytes()))
            if len(buf) >= 100_000:
                conn.executemany("INSERT INTO history VALUES (?,?)", buf)
                buf.clear()
            start = end
        if buf:
            conn.executemany("INSERT INTO history VALUES (?,?)", buf)
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        log(f"user_history.db: {count:,} users, {n:,} train rows")
        assert count <= N_USERS


def build_results() -> None:
    def test_metrics(path: Path) -> dict:
        return json.loads(path.read_text())["test_metrics"]

    rows = {
        "ALS": test_metrics(SRC / "als" / "als_metrics_Books+Electronics.json"),
        "BPR": test_metrics(SRC / "bpr" / "bpr_metrics_Books+Electronics.json"),
        "SASRec": test_metrics(SRC / "sasrec" / "sasrec_metrics_Books+Electronics.json"),
        "LightGCN": json.loads(
            (SRC / "lightgcn" / "artifacts" / "lightgcn" / "lightgcn_summary.json").read_text()
        )["test_protocol"],
    }
    out = OUT / "results" / "latest_eval_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "domain": "Books+Electronics (5-core combined)",
        "n_users": N_USERS,
        "n_items": N_ITEMS,
        "protocol": "sampled 1+100 negatives, N=50000 (LightGCN: full-catalog ranking)",
        "models": rows,
    }, indent=2))
    log(f"results written: {out}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_factors()
    build_sbert()
    build_item_metadata()
    build_history(build_user_mapping())
    build_results()
    log("DONE")


if __name__ == "__main__":
    main()
