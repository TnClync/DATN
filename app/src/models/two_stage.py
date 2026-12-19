"""Two-Stage Retrieval + Cross-Encoder Reranker.

Stage 1: union of CF top-K and SBERT/FAISS top-K (+ popularity).
Stage 2: cross-encoder rerank (bge-reranker-v2-m3) over (query, item_text).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def candidate_union(
    cf_items: list[int],
    sbert_items: list[int],
    popularity_items: list[int] | None = None,
    max_candidates: int = 500,
) -> list[int]:
    seen = set()
    out = []
    for src in (cf_items, sbert_items, popularity_items or []):
        for it in src:
            if it not in seen:
                seen.add(it)
                out.append(it)
                if len(out) >= max_candidates:
                    return out
    return out


def rerank_cross_encoder(
    reranker,
    query: str,
    candidates: list[int],
    item_text_fn: Callable[[int], str],
    batch_size: int = 32,
) -> list[tuple[int, float]]:
    """Returns list of (item_idx, score) sorted desc."""
    pairs = [(query, item_text_fn(it)) for it in candidates]
    scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scored = sorted(zip(candidates, [float(s) for s in scores]), key=lambda x: -x[1])
    return scored


def load_reranker(model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu"):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, device=device, max_length=512)
