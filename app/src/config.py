"""Central configuration for the Deep Hybrid Recommender System.

All paths are relative to the project root. Override via environment variables
when running on Kaggle / different machines.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("DATN_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR = Path(os.environ.get("DATN_DATA_DIR", PROJECT_ROOT / "data"))
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "validation"
TEST_DIR = DATA_DIR / "test"
USER_MAP_DIR = DATA_DIR / "user_mapping"
ITEM_MAP_DIR = DATA_DIR / "item_mapping"
SPLIT_META = DATA_DIR / "split_metadata.json"

# Demo serves only the 5-core Books+Electronics combined artifacts.
ARTIFACTS_DIR = Path(os.environ.get("DATN_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts_combined"))
FACTORS_DIR = ARTIFACTS_DIR / "factors"
SBERT_DIR = ARTIFACTS_DIR / "sbert"
FAISS_DIR = ARTIFACTS_DIR / "faiss"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"

for d in (ARTIFACTS_DIR, FACTORS_DIR, SBERT_DIR, FAISS_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Dimensions
NUM_USERS = 2_575_910
NUM_ITEMS = 930_677
CF_FACTORS = 64
SBERT_DIM = 768   # combined SBERT item embeddings (metadata | reviewer) -> 768-d

# Reproducibility
SEED = 42
""" 
"""
