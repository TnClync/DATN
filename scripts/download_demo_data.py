#!/usr/bin/env python3
"""Download demo data/artifacts needed for local setup.

Usage:
  python scripts/download_demo_data.py

What it downloads:
  - HF (public): item_metadata.db, user_history.db (optional), sbert_item_embeddings_f16.npy
  - Kaggle dataset (needs kaggle.json/API token): sbert_clean_test_scores_fp16.npy
"""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "Clync/datn-deep-hybrid-recommender-data"

HF_FILES = [
    ("artifacts/item_metadata.db", ROOT / "app/artifacts_combined/item_metadata.db", True),
    ("artifacts/user_history.db", ROOT / "app/artifacts_combined/user_history.db", False),
    ("artifacts/sbert/sbert_item_embeddings_f16.npy", ROOT / "artifacts/sbert/sbert_item_embeddings_f16.npy", True),
]

# (dataset, filename_in_dataset, destination, required)
KAGGLE_FILES = [
    (
        "minhteonguyn/sbertclean-eval",
        "sbert_clean_test_scores_fp16.npy",
        ROOT / "Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy",
        True,
    ),
]


def _skip(dst: Path) -> bool:
    return dst.exists() and dst.stat().st_size > 0


def download_hf() -> None:
    from huggingface_hub import hf_hub_download

    for src, dst, required in HF_FILES:
        if _skip(dst):
            print(f"skip (exists): {dst}")
            continue
        print(f"download HF: {src}")
        try:
            p = hf_hub_download(repo_id=HF_REPO, filename=src, repo_type="dataset")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            marker = dst.with_name(dst.name + ".clean_ok")
            marker.write_text("ok\n")
            print(f"ok: {dst} ({dst.stat().st_size/1024/1024:.1f} MB)")
        except Exception as e:
            if required:
                raise
            print(f"optional, skipped: {src} ({e})")


def download_kaggle(force: bool = False) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception:
        print("kaggle package not available; skip Kaggle downloads")
        _print_kaggle_manual()
        return

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        print(f"Kaggle auth failed ({e}); skip Kaggle downloads")
        _print_kaggle_manual()
        return

    for dataset, fname, dst, required in KAGGLE_FILES:
        marker = dst.with_name(dst.name + ".clean_ok")
        if not force and marker.exists() and dst.exists() and dst.stat().st_size > 0:
            print(f"skip (exists): {dst}")
            continue
        print(f"download Kaggle: {dataset}/{fname}")
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            api.dataset_download_file(dataset, file_name=fname, path=str(dst.parent), quiet=False)
            # kaggle may save as .zip
            zipped = dst.parent / (fname + ".zip")
            src = dst.parent / fname
            if zipped.exists() and not src.exists():
                with zipfile.ZipFile(zipped) as z:
                    z.extract(fname, path=str(dst.parent))
                zipped.unlink()
            if not src.exists():
                raise FileNotFoundError(f"Kaggle did not return {fname}")
            os.replace(src, dst)  # overwrite the old score file
            marker.write_text("ok\n")
            print(f"ok: {dst} ({dst.stat().st_size/1024/1024:.1f} MB)")
        except Exception as e:
            if required:
                print(f"ERROR downloading {fname}: {e}")
                _print_kaggle_manual()
                raise
            print(f"optional, skipped: {fname} ({e})")


def _print_kaggle_manual() -> None:
    print("Manual download:")
    for dataset, fname, dst, _ in KAGGLE_FILES:
        print(f"  - https://www.kaggle.com/datasets/{dataset}  (file: {fname})")
        print(f"    -> save to: {dst}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download Kaggle files even if present")
    args = ap.parse_args()
    download_hf()
    download_kaggle(force=args.force)
    print("Done.")


if __name__ == "__main__":
    main()
