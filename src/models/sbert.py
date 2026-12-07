"""SBERT item embeddings + FAISS index builder.

Memory-efficient: builds embeddings in batches, saves float32 .npy and FAISS index.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from ..config import SBERT_DIR, FAISS_DIR, SBERT_DIM, NUM_ITEMS


def load_item_texts(item_text_path: Path | None = None) -> list[str]:
    """Return list of texts aligned with item_idx 0..N-1.

    Falls back to a synthetic text (domain/asin) if no text file present.
    """
    import pandas as pd
    N = NUM_ITEMS
    texts = [f"item {i}" for i in range(N)]
    if item_text_path is not None and Path(item_text_path).exists():
        df = pd.read_parquet(item_text_path)
        # expected columns: item_idx, text
        for _, r in df.iterrows():
            idx = int(r["item_idx"])
            if 0 <= idx < N:
                texts[idx] = str(r.get("text", r.get("title", f"item {idx}")))
    return texts


def build_sbert_embeddings(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                           batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                      convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray, index_type: str = "hnsw"):
    import faiss
    d = embeddings.shape[1]
    if index_type == "hnsw":
        index = faiss.IndexHNSWFlat(d, 32)
        index.hnsw.efConstruction = 200
    elif index_type == "flat":
        index = faiss.IndexFlatIP(d)
    else:
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(quantizer, d, 256, 8, 8)
    index.add(embeddings.astype(np.float32))
    return index


def save_sbert(emb: np.ndarray, index, name: str = "sbert"):
    SBERT_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SBERT_DIR / f"{name}_item_emb_f16.npy", emb.astype(np.float16))
    np.save(SBERT_DIR / f"{name}_item_emb_f32.npy", emb.astype(np.float32))
    import faiss
    faiss.write_index(index, str(FAISS_DIR / f"{name}.index"))


def load_sbert(mmap: bool = False):
    """Load SBERT item embeddings.

    Prefers float16 (compact, ~1.9 GB for 2.46M items) and keeps a memory map
    when requested so the 8 GB deployment does not materialise a float32 copy.
    """
    path = SBERT_DIR / "sbert_item_emb_f16.npy"
    if not path.exists():
        path = SBERT_DIR / "sbert_item_embeddings_f16.npy"
    if not path.exists():
        path = SBERT_DIR / "sbert_item_emb_f32.npy"
    arr = np.load(path, mmap_mode="r" if mmap else None)
    if mmap:
        return arr
    return np.asarray(arr, dtype=np.float32)


def load_faiss_index(path: str | None = None):
    import faiss
    p = path or str(FAISS_DIR / "sbert.index")
    return faiss.read_index(p)


def sbert_topk(index, query_emb: np.ndarray, k: int = 100):
    q = query_emb.reshape(1, -1).astype(np.float32)
    D, I = index.search(q, k)
    return I[0].tolist(), D[0].tolist()
