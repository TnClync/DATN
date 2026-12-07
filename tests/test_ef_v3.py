import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ARTIFACTS_DIR, SBERT_DIR


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "early_fusion_v3" / "early_fusion_v3.pt").exists()
    or not (SBERT_DIR / "sbert_item_embeddings_768_f16.npy").exists(),
    reason="EF V3 artifacts not present",
)
def test_ef_v3_scores_forward():
    from src.serving.pipeline import RecommenderPipeline

    p = RecommenderPipeline()
    p.load()
    cands = np.array([0, 1, 2], dtype=np.int64)
    scores = p._ef_v3_scores(12345, [], cands)
    assert scores is not None
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()
