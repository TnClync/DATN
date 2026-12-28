"""FastAPI backend for the Deep Hybrid Recommender System.

Thesis project: Deep Hybrid Recommender System (45.6M Implicit interactions, 22M users, 3.7M items).
Optimized for 8GB RAM CPU Deployment.
Primary User Input: customerID (e.g. 'A37OJC78HSOXXN' or numeric ID).
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import ARTIFACTS_DIR, RESULTS_DIR, NUM_USERS, NUM_ITEMS, SBERT_DIM
from ..serving.pipeline import RecommenderPipeline
from ..serving.listwise_service import get_listwise_service
import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False

app = FastAPI(title="Deep Hybrid Recommender Studio", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline (lazy)
PIPELINE = None
CURRENT_CF = "als"
DB_PATH = ARTIFACTS_DIR / "customer_mapping.db"

CATEGORIES = [
    ("Audio & High-Fidelity", ["Noise Cancelling", "Spatial Audio", "Bluetooth 5.3", "Lossless", "Hi-Res"]),
    ("Computers & Productivity", ["Mechanical", "Ergonomic", "USB-C Hub", "Thunderbolt 4", "Dual Display"]),
    ("Smart Home & IoT", ["Zigbee", "Matter", "Voice Control", "Energy Saving", "HomeKit"]),
    ("Storage & Memory", ["PCIe Gen4", "NVMe SSD", "Rugged", "2000MB/s", "Shockproof"]),
    ("Mobile & Fast Power", ["GaN Fast Charge", "100W PD", "Braided Nylon", "Multi-Port", "Power Delivery"]),
    ("Wearables & Fitness", ["Heart Rate", "AMOLED", "Titanium Case", "Waterproof 50m", "GPS Tracking"]),
    ("Photography & Creator Studio", ["4K 60FPS", "Optical Stabilization", "Ring Light", "Condenser Mic", "Cold Shoe"]),
    ("Networking & Wireless", ["Wi-Fi 7", "Mesh Network", "Low Latency", "Gigabit LAN", "Beamforming"])
]

BRANDS = ["Sony", "Anker", "Logitech", "Samsung", "Apple", "Bose", "Sennheiser", "Keychron", "SanDisk", "Elgato", "Belkin", "Philips Hue", "Google Nest", "DJI", "Asus ROG"]

NOUNS = [
    "Noise Cancelling Headphones", "Wireless Mechanical Keyboard", "Ultra-Fast Portable NVMe SSD",
    "100W GaN 4-Port Fast Charger", "Smart Color Ambiance Light Strip", "Studio HD Streaming Webcam",
    "Smart Mesh Wi-Fi Router", "Pro Smartwatch Fitness Tracker", "True Wireless Spatial Audio Earbuds",
    "Multi-Function USB-C Docking Station", "Dynamic Podcast XLR Microphone", "Magnetic Wireless Car Charger"
]


def resolve_customer(customer_input: str | int | None, user_idx_input: int | None = None) -> tuple[str, int, str]:
    """Resolve customerID (string or int) to (customer_id, user_idx, status)."""
    conn = None
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)

    if customer_input is not None:
        c_str = str(customer_input).strip()
        # Check if numeric
        if c_str.isdigit():
            u_idx = int(c_str)
            if conn:
                r = conn.execute("SELECT customer_id FROM users WHERE user_idx = ?", (u_idx,)).fetchone()
                if r:
                    return r[0], u_idx, "Warm-Start"
            return f"CUST_{u_idx}", u_idx, "Indexed User"
        else:
            # String reviewerID/customerID
            if conn:
                r = conn.execute("SELECT user_idx FROM users WHERE customer_id = ?", (c_str,)).fetchone()
                if r:
                    return c_str, r[0], "Verified Amazon Customer"
            # Cold-start fallback
            fallback_idx = abs(hash(c_str)) % 300000
            return c_str, fallback_idx, "Cold-Start (New Customer)"

    if user_idx_input is not None:
        if conn:
            r = conn.execute("SELECT customer_id FROM users WHERE user_idx = ?", (user_idx_input,)).fetchone()
            if r:
                return r[0], user_idx_input, "Warm-Start"
        return f"CUST_{user_idx_input}", user_idx_input, "Indexed User"

    return "A37OJC78HSOXXN", 5, "Warm-Start"


def _upgrade_amazon_thumb(url: str) -> str:
    """Upgrade tiny Amazon thumbnail suffixes (e.g. ._SS40_.) to ._SL500_."""
    if "images/I/" in url:
        return re.sub(r"\._[^/]+_\.(jpg|jpeg|png|webp)$", r"._SL500_.\1", url, flags=re.IGNORECASE)
    return url


def _resolve_image_url(meta: dict[str, Any]) -> str:
    """Return a usable product image URL from metadata or Amazon ASIN fallback."""
    raw = str(meta.get("imageURL") or "").strip()
    if raw:
        m = re.search(r"https?://[^\s'\"|\]]+", raw)
        if m:
            url = m.group(0)
            if url.startswith("http://"):
                url = "https://" + url[len("http://"):]
            return _upgrade_amazon_thumb(url)
    asin = str(meta.get("asin") or "").strip()
    if asin and (len(asin) == 10 or (len(asin) >= 8 and not asin.isdigit())):
        return f"https://images-na.ssl-images-amazon.com/images/P/{asin}.01._SCLZZZZZZZ_.jpg"
    return ""


_DEMO_PRODUCTS = None

def _load_demo_products():
    global _DEMO_PRODUCTS
    if _DEMO_PRODUCTS is None:
        p = Path(__file__).resolve().parents[3] / "model_demo/demo_products.json"
        if p.exists():
            items = json.loads(p.read_text())
            _DEMO_PRODUCTS = {int(it["candidate"]): it for it in items}
        else:
            _DEMO_PRODUCTS = {}
    return _DEMO_PRODUCTS


_META_MAP = None


def _metadata_idx(item_idx: int) -> int:
    """0-based model item id -> item_idx in item_metadata.db (matched by ASIN). -1 if unknown."""
    global _META_MAP
    if _META_MAP is None:
        import gzip
        with gzip.open(Path(__file__).resolve().parents[1] / "serving" / "item_idx_to_metadata.npy.gz") as f:
            _META_MAP = np.load(f)
    return int(_META_MAP[item_idx]) if 0 <= item_idx < len(_META_MAP) else -1


def get_item_metadata(item_idx: int) -> dict[str, Any]:
    # Public API uses ORIGINAL item ids: pipeline.recommend already maps compact rows
    # through item_ids before returning. Do not map again (double mapping shows wrong items).
    orig_idx = _metadata_idx(int(item_idx))
    # Real metadata from SQLite DB (built from raw nguynteo/item-profile). No fabrication.
    try:
        conn = sqlite3.connect(str(ARTIFACTS_DIR / "item_metadata.db"))
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM items WHERE item_idx = ?", (orig_idx,)).fetchone()
        conn.close()
        if row:
            meta = {
                k: ("" if row[k] is None else (html.unescape(row[k]) if isinstance(row[k], str) and k in ("title", "category", "brand", "description") else row[k]))
                for k in row.keys()
            }
            meta["item_idx"] = int(item_idx)
            meta["orig_item_idx"] = int(orig_idx)
            if not meta.get("title"):
                meta["title"] = f"Item {item_idx}"
            meta["image_url"] = _resolve_image_url(meta)
            meta.setdefault("in_stock", True)
            return meta
    except Exception:
        pass
    demo = _load_demo_products().get(orig_idx)
    if demo:
        return {
            "item_idx": int(item_idx),
            "orig_item_idx": int(orig_idx),
            "asin": f"DEMO-{orig_idx}",
            "title": demo.get("name", f"Item {item_idx}"),
            "brand": demo.get("brand", ""),
            "category": demo.get("category", ""),
            "price": demo.get("price", ""),
            "image_url": demo.get("image", ""),
            "description": "Demo product (metadata demo).",
            "in_stock": True,
            "metadata_source": "demo_products.json",
        }
    return {
        "item_idx": int(item_idx),
        "orig_item_idx": int(orig_idx),
        "asin": str(orig_idx),
        "title": f"Item {item_idx}",
        "brand": "",
        "category": "",
        "price": "",
        "description": "",
        "feature": "",
        "also_buy": "",
        "also_view": "",
        "metadata_source": "",
        "product_text": "",
        "in_stock": True,
    }


def get_pipeline(cf_name: str | None = None):
    global PIPELINE, CURRENT_CF
    if cf_name and cf_name in ("als", "bpr") and cf_name != CURRENT_CF:
        CURRENT_CF = cf_name
        PIPELINE = None
    if PIPELINE is None:
        PIPELINE = RecommenderPipeline(cf_model_name=CURRENT_CF, use_reranker=False)
        PIPELINE.load()
    return PIPELINE


class RecommendRequest(BaseModel):
    customer_id: str | int | None = None
    user_idx: int | None = None
    model: str = "late_fusion"
    k: int = 10
    alpha: float = 0.65
    history: list[int] | None = None
    min_interactions: int = 5
    token: str | None = None


@app.get("/health")
def health():
    return {
        "status": "online",
        "num_users": NUM_USERS,
        "num_items": NUM_ITEMS,
        "current_cf": CURRENT_CF,
        "customer_id_support": True,
        "memory_friendly": "8GB RAM CPU Optimized",
        "device": "CPU (float16 mmap)",
    }


@app.get("/metrics")
def metrics():
    """Report-consistent eval summary (5000 / 20000 users) for the dashboard."""
    for p in [
        ARTIFACTS_DIR / "results" / "per_user_stats.json",
        Path(__file__).resolve().parents[2] / "docs" / "results" / "per_user_stats.json",
        ARTIFACTS_DIR / "results" / "latest_eval_summary.json",
        RESULTS_DIR / "latest_eval_summary.json",
        Path(__file__).resolve().parents[2] / "docs" / "results" / "latest_eval_summary.json",
    ]:
        if p.exists():
            try:
                return {"ok": True, "source": str(p), "summary": json.loads(p.read_text())}
            except Exception as e:
                return {"ok": False, "error": str(e), "source": str(p)}
    return {"ok": False, "error": "latest_eval_summary.json not found"}


@app.get("/models")
@app.get("/v1/models")
def models():
    return {
        "models": [
            {"id": "lightgcn", "name": "LightGCN (graph CF)", "type": "Graph CF", "desc": "5-core combined, factors=64, 3 propagation layers"},
            {"id": "als", "name": "ALS (implicit)", "type": "Collaborative", "desc": "5-core combined, factors=64, sampled 1+100 Hit@10=0.6578"},
            {"id": "bpr", "name": "BPR (pairwise MF)", "type": "Collaborative", "desc": "5-core combined, factors=64, sampled 1+100 Hit@10=0.5397"},
            {"id": "sbert", "name": "SBERT Content-Based", "type": "Content", "desc": "all-MiniLM-L6-v2, 768-d (384 meta + 384 review), 930,677 items"},
            {"id": "late_fusion", "name": "Late Fusion (ALS + SBERT)", "type": "Hybrid", "desc": "Linear α·ALS + (1−α)·SBERT over the combined item space"},
            {"id": "listwise_mlp_10ep", "name": "Listwise MLP 2-branch (ALS+SASRec)", "type": "Hybrid Rerank (fallback realtime)", "desc": "Fallback realtime khi thiếu SBERT embedding: HR@10 0.7661, NDCG@10 0.5830 (1+100)"},
            {"id": "listwise_mlp_3b_sbert", "name": "Listwise MLP 3-branch + SBERT (chốt)", "type": "Hybrid Rerank (offline + realtime)", "desc": "Model chốt: HR@10 0.8009, NDCG@10 0.6122 (1+100, clean test 2,428,022 users). Realtime dùng được khi có sbert_item_embeddings_f16.npy."}
        ]
    }


_HISTORY_DB = ARTIFACTS_DIR / "user_history.db"
_AUTH_DB = ARTIFACTS_DIR / "demo_auth.db"
_EVENTS_DB = ARTIFACTS_DIR / "demo_events.db"
_TOKENS: dict[str, int] = {}


def _hash_pw(salt: str, password: str) -> str:
    # Demo-only auth: not for production use.
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def _init_auth_db():
    with sqlite3.connect(str(_AUTH_DB)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS users ("
                     "username TEXT PRIMARY KEY, salt TEXT, pwd_hash TEXT, user_idx INTEGER)")
        if not conn.execute("SELECT 1 FROM users").fetchone():
            # Pick a real combined user with enough train history (>=5 items).
            demo_uidx = 0
            try:
                with sqlite3.connect(str(_HISTORY_DB)) as hconn:
                    row = hconn.execute(
                        "SELECT user_idx FROM history WHERE length(items) >= ? "
                        "ORDER BY user_idx LIMIT 1", (20,)
                    ).fetchone()
                if row:
                    demo_uidx = int(row[0])
            except Exception:
                pass
            salt = secrets.token_hex(16)
            conn.execute("INSERT INTO users VALUES (?, ?, ?, ?)",
                         ("demo", salt, _hash_pw(salt, "demo123"), demo_uidx))


def _init_events_db():
    with sqlite3.connect(str(_EVENTS_DB)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS events ("
                     "id INTEGER PRIMARY KEY AUTOINCREMENT, user_idx INTEGER, "
                     "item_idx INTEGER, action TEXT, ts REAL)")


def _token_user(token: str | None) -> int | None:
    return _TOKENS.get(token or "")


def _demo_history(user_idx: int, limit: int = 50) -> list[int]:
    _init_events_db()
    with sqlite3.connect(str(_EVENTS_DB)) as conn:
        rows = conn.execute(
            "SELECT item_idx FROM events WHERE user_idx = ? GROUP BY item_idx "
            "ORDER BY MAX(id) DESC LIMIT ?", (int(user_idx), limit)
        ).fetchall()
    return [int(r[0]) for r in rows]


class AuthRequest(BaseModel):
    username: str
    password: str
    user_idx: int | None = None


class InteractRequest(BaseModel):
    token: str
    item_idx: int
    action: str = "view"


@app.post("/auth/register")
def register(req: AuthRequest):
    _init_auth_db()
    username = req.username.strip()
    if not username or not req.password:
        raise HTTPException(status_code=400, detail="username/password required")
    with sqlite3.connect(str(_AUTH_DB)) as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise HTTPException(status_code=409, detail="username already exists")
        uidx = req.user_idx
        if uidx is None:
            uidx = int(hashlib.sha256(username.encode("utf-8")).hexdigest()[:8], 16) % NUM_USERS
        salt = secrets.token_hex(16)
        conn.execute("INSERT INTO users VALUES (?, ?, ?, ?)",
                     (username, salt, _hash_pw(salt, req.password), int(uidx)))
    token = secrets.token_hex(24)
    _TOKENS[token] = int(uidx)
    return {"token": token, "username": username, "user_idx": int(uidx), "customer_id": f"@{username}"}


@app.post("/auth/login")
def login(req: AuthRequest):
    _init_auth_db()
    with sqlite3.connect(str(_AUTH_DB)) as conn:
        row = conn.execute("SELECT salt, pwd_hash, user_idx FROM users WHERE username = ?",
                           (req.username.strip(),)).fetchone()
    if not row or _hash_pw(row[0], req.password) != row[1]:
        raise HTTPException(status_code=401, detail="invalid username or password")
    token = secrets.token_hex(24)
    _TOKENS[token] = int(row[2])
    return {"token": token, "username": req.username.strip(), "user_idx": int(row[2]),
            "customer_id": f"@{req.username.strip()}"}


@app.get("/auth/me")
def auth_me(token: str):
    uidx = _token_user(token)
    if uidx is None:
        raise HTTPException(status_code=401, detail="invalid token")
    return {"user_idx": uidx, "history_size": len(_demo_history(uidx)) + len(get_user_history(uidx))}


@app.post("/interact")
def interact(req: InteractRequest):
    uidx = _token_user(req.token)
    if uidx is None:
        raise HTTPException(status_code=401, detail="login required")
    if req.item_idx < 0 or req.item_idx >= NUM_ITEMS:
        raise HTTPException(status_code=400, detail="item_idx out of range")
    _init_events_db()
    with sqlite3.connect(str(_EVENTS_DB)) as conn:
        conn.execute("INSERT INTO events (user_idx, item_idx, action, ts) VALUES (?, ?, ?, ?)",
                     (int(uidx), int(req.item_idx), req.action[:20], time.time()))
    hist = list(dict.fromkeys(_demo_history(uidx) + get_user_history(uidx)))
    return {"ok": True, "history_size": len(hist), "history_source": "demo_login"}


@app.get("/history")
def demo_history(token: str):
    uidx = _token_user(token)
    if uidx is None:
        raise HTTPException(status_code=401, detail="invalid token")
    items = list(dict.fromkeys(_demo_history(uidx) + get_user_history(uidx)))
    return {"user_idx": uidx, "history_size": len(items), "items": items[:50], "history_source": "demo_login"}


def get_user_history(user_idx: int, limit: int = 50) -> list[int]:
    """Recent train-split items of a user (latest first, original item ids).

    Used when the client does not pass a history: the content / deep hybrid
    heads need a profile, otherwise they collapse to pure CF (and alpha has
    no effect on the ranking).
    """
    if not _HISTORY_DB.exists():
        return []
    try:
        conn = sqlite3.connect(str(_HISTORY_DB))
        row = conn.execute("SELECT items FROM history WHERE user_idx = ?",
                           (int(user_idx),)).fetchone()
        conn.close()
        if not row or row[0] is None:
            return []
        arr = np.frombuffer(row[0], dtype=np.int32)
        return [int(x) for x in arr[:limit]]
    except Exception:
        return []


def _listing_key(meta: dict[str, Any]) -> str | None:
    """Key identifying a *listing*, not an item id.

    The Amazon catalog contains many duplicate listings of the same product
    (same title + brand, different item_idx). Recommenders score them almost
    identically, so the same product shows up several times in one page.
    """
    title = " ".join(html.unescape(str(meta.get("title") or "")).lower().split())
    if len(title) < 3 or title.startswith("item "):
        return None                      # placeholder title -> never collapse
    brand = " ".join(html.unescape(str(meta.get("brand") or "")).lower().split())
    return f"{title}|{brand}"


def _dedup_listings(items: list[int], metas: list[dict[str, Any]], k: int):
    """Keep the first listing of each product, then fill up to k if needed."""
    seen: set[str] = set()
    out_items: list[int] = []
    out_metas: list[dict[str, Any]] = []
    leftovers: list[tuple[int, dict[str, Any]]] = []
    for it, meta in zip(items, metas):
        key = _listing_key(meta)
        if key is not None and key in seen:
            leftovers.append((it, meta))
            continue
        if key is not None:
            seen.add(key)
        out_items.append(it)
        out_metas.append(meta)
        if len(out_items) >= k:
            break
    # Not enough unique products: pad with duplicate listings rather than
    # returning a short page.
    for it, meta in leftovers:
        if len(out_items) >= k:
            break
        out_items.append(it)
        out_metas.append(meta)
    return out_items[:k], out_metas[:k]


@app.post("/recommend")
def recommend(req: RecommendRequest):
    cid, uidx, user_status = resolve_customer(req.customer_id, req.user_idx)

    if req.k < 1 or req.k > 100:
        raise HTTPException(status_code=400, detail="k must be 1..100")
    if req.user_idx is not None and (req.user_idx < 0 or req.user_idx >= NUM_USERS):
        raise HTTPException(status_code=400, detail="user_idx out of range")
    if req.token is not None:
        logged_idx = _token_user(req.token)
        if logged_idx is None:
            raise HTTPException(status_code=401, detail="invalid token")
        uidx = logged_idx
        cid = f"@{req.customer_id}" if req.customer_id else f"user_{uidx}"

    alpha = max(0.0, min(0.8, float(req.alpha)))
    min_interactions = max(1, int(req.min_interactions))

    # Best model: score the submitted interaction history with the listwise reranker.
    # Prefers 3-branch (+SBERT) when SBERT embeddings exist; else 2-branch. Empty history => mostpop.
    if req.model in ("listwise_mlp_10ep", "listwise_mlp_3b_sbert", "best"):
        t0 = time.perf_counter()
        svc = get_listwise_service()
        if req.history is not None:
            history = list(dict.fromkeys(int(i) for i in req.history if 0 <= int(i) < svc.num_items))
            history_source = "request"
        elif req.token is not None:
            history = list(dict.fromkeys(
                int(i) for i in (_demo_history(uidx) + get_user_history(uidx))
                if 0 <= int(i) < svc.num_items
            ))
            history_source = "demo_login"
        else:
            history, history_source = [], "none"
        try:
            raw_items, rank_source = svc.recommend(
                history, req.k, min_interactions=min_interactions
            )
        except Exception:
            raw_items, rank_source = list(range(min(req.k, 50))), "fallback"
        raw_meta = [get_item_metadata(it) for it in raw_items]
        items, items_meta = _dedup_listings(raw_items, raw_meta, req.k)
        model_name = getattr(svc, "model_name", "listwise_mlp_10ep")
        return {
            "customer_id": cid,
            "user_idx": uidx,
            "user_status": user_status,
            "model": model_name,
            "alpha": alpha,
            "k": req.k,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "items": items,
            "items_meta": items_meta,
            "model_status": {"listwise": rank_source},
            "history_size": len(history),
            "history_source": history_source,
            "min_interactions": min_interactions,
            "enough_history": rank_source == "listwise",
            "message": (
                f"Đã dùng {model_name} trên {len(history)} tương tác."
                if rank_source == "listwise" else
                f"User mới ({len(history)}/{min_interactions} tương tác) — gợi ý phổ biến (mostpop)."
            ),
        }

    cf_override = "bpr" if req.model == "bpr" else "als" if req.model == "als" else None
    t0 = time.perf_counter()
    pl = get_pipeline(cf_override)
    if req.token is not None:
        history = list(dict.fromkeys(_demo_history(uidx) + get_user_history(uidx)))
        history_source = "demo_login"
    else:
        history = list(req.history or [])
        history_source = "request"
        if not history:
            history = get_user_history(uidx)
            history_source = "train_split" if history else "none"

    history_size = len(history)
    not_enough = history_size < min_interactions

    # ask for extra candidates so duplicate listings can be collapsed
    pool = min(max(req.k * 4, req.k + 30), 400)
    raw_items = pl.recommend(
        user_idx=uidx,
        user_history=history,
        k=pool,
        model=req.model,
        alpha=alpha,
    )
    raw_meta = [get_item_metadata(it) for it in raw_items]
    items, items_meta = _dedup_listings(raw_items, raw_meta, req.k)
    if not items:
        # demo fallback when artifacts are missing
        demo_ids = list(range(min(req.k, 50)))
        raw_meta = [get_item_metadata(it) for it in demo_ids]
        items, items_meta = _dedup_listings(demo_ids, raw_meta, req.k)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    ms = getattr(pl, "head_status", {}) or {}
    graph_models = ("early_fusion_v3", "graph_light_gated", "two_tower", "transformer")
    sb_mat = getattr(pl, "sbert_emb_768" if req.model in graph_models else "sbert_emb", None)
    sdim = int(sb_mat.shape[1]) if sb_mat is not None and hasattr(sb_mat, "shape") else None
    return {
        "customer_id": cid,
        "user_idx": uidx,
        "user_status": user_status,
        "model": req.model,
        "alpha": alpha,
        "k": req.k,
        "latency_ms": latency_ms,
        "items": items,
        "items_meta": items_meta,
        "model_status": ms,
        "sbert_dim": sdim,
        "history_size": history_size,
        "history_source": history_source,
        "min_interactions": min_interactions,
        "enough_history": not not_enough,
        "message": (
            f"Đủ {history_size} tương tác (>= {min_interactions}). Gợi ý top {req.k} sản phẩm user có thể quan tâm."
            if not not_enough else
            f"User mới ({history_size}/{min_interactions} tương tác) — đang hiển thị gợi ý phổ biến/CF để khám phá."
        ),
    }


@app.get("/users/sample")
def users_sample(n: int = 15):
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        # Fetch diverse sample
        rows = conn.execute(
            "SELECT customer_id, user_idx FROM users WHERE user_idx < 100000 ORDER BY user_idx LIMIT 200"
        ).fetchall()
        if rows:
            sub = random.sample(rows, min(n, len(rows)))
            users = []
            for cid, uidx in sub:
                users.append({
                    "customer_id": cid,
                    "user_idx": uidx,
                    "label": cid,
                    "tier": "Verified Customer" if uidx % 2 == 0 else "Prime VIP",
                    "interactions": (uidx % 45) + 8
                })
            return {"users": users}

    return {
        "users": [
            {"customer_id": "A37OJC78HSOXXN", "user_idx": 5, "label": "A37OJC78HSOXXN", "tier": "Prime VIP", "interactions": 34},
            {"customer_id": "AMBMXKEZVXZ3Q", "user_idx": 7, "label": "AMBMXKEZVXZ3Q", "tier": "Verified Customer", "interactions": 28},
            {"customer_id": "AFU097OJSAEZS", "user_idx": 8, "label": "AFU097OJSAEZS", "tier": "Active Shopper", "interactions": 22},
            {"customer_id": "AZ0PZ01P37EJD", "user_idx": 14, "label": "AZ0PZ01P37EJD", "tier": "Audio & Tech Enthusiast", "interactions": 45},
            {"customer_id": "AJNGL98FYX97U", "user_idx": 24, "label": "AJNGL98FYX97U", "tier": "Smart Home Explorer", "interactions": 19},
        ]
    }


@app.get("/items/{item_idx}")
def item_info(item_idx: int):
    if item_idx < 0 or item_idx >= NUM_ITEMS:
        raise HTTPException(status_code=400, detail="item_idx out of range")
    return get_item_metadata(item_idx)


# --- Simulation cache (lazy) ---
_SIM_CACHE = None
_SIM_FACTORS = {}


def _load_sim_cache():
    global _SIM_CACHE
    if _SIM_CACHE is not None:
        return _SIM_CACHE
    p = ARTIFACTS_DIR / "simulation" / "sim_eval_cache.npz"
    if not p.exists():
        return None
    z = np.load(p)
    _SIM_CACHE = {
        "user_rows": z["user_rows"],
        "hist_offsets": z["hist_offsets"],
        "hist_items": z["hist_items"],
        "pos_offsets": z["pos_offsets"],
        "pos_items": z["pos_items"],
    }
    return _SIM_CACHE


def _load_sim_factors():
    if _SIM_FACTORS:
        return _SIM_FACTORS
    fd = ARTIFACTS_DIR / "factors"
    _SIM_FACTORS["als_uf"] = np.load(fd / "als_user_factors_f16.npy", mmap_mode="r").astype(np.float32)
    _SIM_FACTORS["als_it"] = np.load(fd / "als_item_factors_f16.npy").astype(np.float32)
    _SIM_FACTORS["bpr_uf"] = np.load(fd / "bpr_user_factors_f16.npy", mmap_mode="r").astype(np.float32)
    _SIM_FACTORS["bpr_it"] = np.load(fd / "bpr_item_factors_f16.npy").astype(np.float32)
    sb = np.load(ARTIFACTS_DIR / "sbert" / "sbert_item_embeddings_f16.npy", mmap_mode="r")
    _SIM_FACTORS["sbert_emb"] = np.asarray(sb[:200000], dtype=np.float32)
    # deep heads
    if _HAS_TORCH:
        from ..models.gated_fusion import AdaptiveLightGate
        from ..models.early_fusion import DeepCrossFusion
        gp = ARTIFACTS_DIR / "models" / "light_gated_fusion.pt"
        dp = ARTIFACTS_DIR / "models" / "deep_early_fusion.pt"
        if gp.exists():
            try:
                sd = torch.load(gp, map_location="cpu")
                sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
                in_f = int(sd["gate_net.0.weight"].shape[1]) if "gate_net.0.weight" in sd else 32 + 32 + int(_SIM_FACTORS["sbert_emb"].shape[1])
                m = AdaptiveLightGate(in_features=in_f); m.load_state_dict(sd); m.eval()
                _SIM_FACTORS["gate"] = m
            except Exception as exc:
                print("light_gated head load failed, skip:", exc)
                _SIM_FACTORS["gate"] = None
        if dp.exists():
            try:
                sd = torch.load(dp, map_location="cpu")
                sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
                in_d = int(sd["cross.0.weight"].shape[1]) if "cross.0.weight" in sd else 32 + 32 + int(_SIM_FACTORS["sbert_emb"].shape[1])
                m = DeepCrossFusion(in_dim=in_d); m.load_state_dict(sd); m.eval()
                _SIM_FACTORS["deep"] = m
            except Exception as exc:
                print("deep_early head load failed, skip:", exc)
                _SIM_FACTORS["deep"] = None
    return _SIM_FACTORS


class SimRequest(BaseModel):
    users: int = 500
    negatives: int = 99
    alpha: float = 0.65


@app.post("/simulate")
def simulate(req: SimRequest):
    cache = _load_sim_cache()
    if cache is None:
        raise HTTPException(status_code=404, detail="simulation cache not found; run scripts/pipeline/10_build_sim_cache.py")
    f = _load_sim_factors()
    n = min(max(50, req.users), len(cache["user_rows"]))
    K = min(max(19, req.negatives), 99)
    CATALOG = 200000
    rng = np.random.default_rng(42 + req.users + req.negatives)

    user_rows_sel = cache["user_rows"][:n].astype(np.int64)
    # gather histories & positives
    h_off = cache["hist_offsets"]; h_items = cache["hist_items"]
    p_off = cache["pos_offsets"]; p_items = cache["pos_items"]

    hists = []
    pos_lists = []
    for i in range(n):
        h = h_items[h_off[i]:h_off[i + 1]].tolist()
        ps = p_items[p_off[i]:p_off[i + 1]].tolist()
        hists.append(h)
        pos_lists.append(ps)

    # build candidate matrix
    cands = np.empty((n, 1 + K), dtype=np.int64)
    gt_pos = np.empty(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)
    for i in range(n):
        ps = pos_lists[i]
        if not ps:
            valid[i] = False
            continue
        gt = int(rng.choice(ps))
        banned = set(hists[i]) | set(ps)
        banned.discard(gt)
        negs = []
        seen = set()
        # draw in chunks
        while len(negs) < K:
            draw = rng.integers(0, CATALOG, size=K * 4)
            for x in draw:
                x = int(x)
                if x in banned or x == gt or x in seen:
                    continue
                seen.add(x)
                negs.append(x)
                if len(negs) == K:
                    break
        if len(negs) < K:
            valid[i] = False
            continue
        arr = np.array([gt] + negs, dtype=np.int64)
        rng.shuffle(arr)
        cands[i] = arr
        gt_pos[i] = int(np.where(arr == gt)[0][0])

    mask = valid
    if not mask.any():
        raise HTTPException(status_code=400, detail="no valid users")
    cands = cands[mask]
    gt_pos = gt_pos[mask]
    uf_sel = user_rows_sel[mask]
    hists_sel = [hists[i] for i in range(n) if mask[i]]
    U = len(cands)

    # SBERT user profiles (infer dim from artifact for compatibility)
    sbert_emb = f["sbert_emb"]
    sdim = int(sbert_emb.shape[1]) if hasattr(sbert_emb, 'shape') and sbert_emb.ndim == 2 else SBERT_DIM
    usbert = np.zeros((U, sdim), dtype=np.float32)
    for i, h in enumerate(hists_sel):
        if h:
            v = np.asarray(sbert_emb[h], dtype=np.float32).mean(axis=0)
            nn_ = np.linalg.norm(v)
            usbert[i] = (v / nn_) if nn_ > 1e-8 else 0.0

    # factors
    als_uf = f["als_uf"]; als_it = f["als_it"]
    bpr_uf = f["bpr_uf"]; bpr_it = f["bpr_it"]

    def score_cf(uf, itf):
        items = itf[cands]  # U x K x d
        users = uf[uf_sel]  # U x d
        return np.einsum("ukd,ud->uk", items, users, optimize=True)

    cf_als = score_cf(als_uf, als_it)
    cf_bpr = score_cf(bpr_uf, bpr_it)
    # sbert scores
    sb_items = sbert_emb[cands]  # U x K x SBERT_DIM
    sb_scores = np.einsum("ukd,ud->uk", sb_items, usbert, optimize=True)

    def minmax_rows(x):
        mn = x.min(axis=1, keepdims=True)
        mx = x.max(axis=1, keepdims=True)
        rng_ = mx - mn
        return np.where(rng_ < 1e-8, 0.0, (x - mn) / np.maximum(rng_, 1e-8))

    # late fusion (alpha)
    alpha = max(0.0, min(0.8, float(req.alpha)))
    late = alpha * minmax_rows(cf_als) + (1 - alpha) * minmax_rows(sb_scores)

    # deep heads
    scores_gate = None
    scores_deep = None
    if _HAS_TORCH and ("gate" in f or "deep" in f):
        uf_rep = np.repeat(als_uf[uf_sel][:, None, :], 1 + K, axis=1).reshape(U * (1 + K), -1)
        i_cf = als_it[cands].reshape(U * (1 + K), -1)
        i_sb = sbert_emb[cands].reshape(U * (1 + K), -1)
        usbert_rep = np.repeat(usbert[:, None, :], 1 + K, axis=1).reshape(U * (1 + K), -1)
        cf_raw = np.einsum("nd,nd->n", i_cf, uf_rep, optimize=True).astype(np.float32)
        sb_raw = np.einsum("nd,nd->n", i_sb, usbert_rep, optimize=True).astype(np.float32)
        if "gate" in f:
            out = np.empty(U * (1 + K), dtype=np.float32)
            bs = 4096
            with torch.no_grad():
                for s in range(0, len(out), bs):
                    e = min(s + bs, len(out))
                    bu = torch.tensor(uf_rep[s:e], dtype=torch.float32)
                    bi = torch.tensor(i_cf[s:e], dtype=torch.float32)
                    bs_ = torch.tensor(i_sb[s:e], dtype=torch.float32)
                    bcf = torch.tensor(cf_raw[s:e], dtype=torch.float32)
                    bsb = torch.tensor(sb_raw[s:e], dtype=torch.float32)
                    fused, _ = f["gate"](bu, bi, bs_, bcf, bsb)
                    out[s:e] = fused.numpy()
            scores_gate = out.reshape(U, 1 + K)
        if "deep" in f:
            out = np.empty(U * (1 + K), dtype=np.float32)
            feats = np.concatenate([uf_rep, i_cf, i_sb], axis=1).astype(np.float32)
            bs = 4096
            with torch.no_grad():
                for s in range(0, len(out), bs):
                    e = min(s + bs, len(out))
                    logits = f["deep"](torch.tensor(feats[s:e], dtype=torch.float32)).numpy()
                    out[s:e] = logits
            scores_deep = out.reshape(U, 1 + K)

    def metrics_from_scores(scores):
        order = np.argsort(-scores, axis=1)
        pos = (order == gt_pos[:, None]).argmax(axis=1)
        return {
            "hr5": round(float((pos < 5).mean()), 4),
            "hr10": round(float((pos < 10).mean()), 4),
            "hr20": round(float((pos < 20).mean()), 4),
            "ndcg10": round(float(np.where(pos < 10, 1.0 / np.log2(pos + 2), 0.0).mean()), 4),
            "mrr": round(float((1.0 / (pos + 1)).mean()), 4),
        }

    results = []
    results.append({"id": "als", "name": "ALS Collaborative Filtering", **metrics_from_scores(cf_als)})
    results.append({"id": "bpr", "name": "BPR Bayesian Ranking", **metrics_from_scores(cf_bpr)})
    results.append({"id": "sbert", "name": "SBERT Content-Based", **metrics_from_scores(sb_scores)})
    results.append({"id": "late_fusion", "name": f"Late Fusion (α={alpha})", **metrics_from_scores(late)})
    if scores_gate is not None:
        results.append({"id": "light_gated", "name": "Light Gated Late Fusion", **metrics_from_scores(scores_gate)})
    if scores_deep is not None:
        results.append({"id": "deep_early", "name": "Deep Early Fusion (DCN)", **metrics_from_scores(scores_deep)})

    return {
        "n_users": int(U),
        "negatives": int(K),
        "alpha": alpha,
        "models": results,
    }


# --- Clean reranker demo (offline 1+100, Books+Electronics) ---
# Data sources (local artifacts; not committed as large binaries except model_demo/*.pt).
_DEMO_DATA = {
    "sas_scores": "Kaggle/outputs/sasrec_clean_test_scores_fp16.npy",
    "als_scores": "Kaggle/outputs/als_clean_test_scores_fp16.npy",
    "sbert_scores": "Kaggle/models/fusion_sbert_rerank/sbert_test_scores_fp16.npy",
    "prepped_npz": "Kaggle/cache_prepped/prepped_Books_Electronics_m0.npz",
    "cands": "Kaggle/outputs/sasrec_clean_test_cands_i32.npy",
    "products": "model_demo/demo_products.json",
    "model_2b": "model_demo/listwise_mlp_10ep.pt",
    "model_3b": "Kaggle/outputs/sbert_fusion_suite/listwise_mlp_3b_sbert.pt",
}
_CLEAN = {"loaded": False, "sas": None, "als": None, "sbert": None, "model": None, "model_name": "", "n": 0}


def _load_clean_demo(use_3b: bool = True):
    key = "3b" if use_3b else "2b"
    if _CLEAN.get("key") == key and _CLEAN.get("loaded"):
        return _CLEAN
    root = Path(__file__).resolve().parents[3]
    sas_p = root / _DEMO_DATA["sas_scores"]
    als_p = root / _DEMO_DATA["als_scores"]
    sb_p = root / _DEMO_DATA["sbert_scores"]
    state_p = root / (_DEMO_DATA["model_3b"] if use_3b else _DEMO_DATA["model_2b"])
    npz_p = root / _DEMO_DATA["prepped_npz"]
    missing = [str(p) for p in [sas_p, als_p, state_p] + ([sb_p] if use_3b else []) if not p.exists()]
    if missing:
        _CLEAN["loaded"] = True
        _CLEAN["error"] = f"missing clean demo data: {', '.join(Path(m).name for m in missing)}"
        _CLEAN["missing_paths"] = missing
        return _CLEAN
    try:
        import numpy as _np
        from ..models.early_mlp_reranker import load_listwise_reranker, score_candidates
        _CLEAN["sas"] = _np.load(sas_p, mmap_mode="r")
        _CLEAN["als"] = _np.load(als_p, mmap_mode="r")
        _CLEAN["sbert"] = _np.load(sb_p, mmap_mode="r") if use_3b else None
        _CLEAN["model"] = load_listwise_reranker(state_p)
        _CLEAN["model_name"] = "listwise_mlp_3b_sbert" if use_3b else "listwise_mlp_10ep"
        _CLEAN["score_fn"] = score_candidates
        _CLEAN["n"] = len(_CLEAN["sas"])
        _CLEAN["hist"] = None
        if npz_p.exists():
            z = _np.load(npz_p)
            users = z["eval_users"]
            tr_off, va_off = z["tr_off"], z["va_off"]
            _CLEAN["hist"] = _np.array([int(tr_off[u + 1] - tr_off[u]) + int(va_off[u + 1] - va_off[u]) for u in users], dtype=_np.int32)
            _CLEAN["users"] = users
        cands_p = root / _DEMO_DATA["cands"]
        _CLEAN["cands"] = _np.load(cands_p, mmap_mode="r") if cands_p.exists() else None
        prod_p = root / _DEMO_DATA["products"]
        _CLEAN["products"] = json.loads(prod_p.read_text()) if prod_p.exists() else []
        _CLEAN["loaded"] = True
        _CLEAN["error"] = None
        _CLEAN["key"] = key
    except Exception as e:
        _CLEAN["loaded"] = True
        _CLEAN["error"] = f"cannot load clean demo data (run git lfs pull?): {e}"
        _CLEAN["key"] = key
    return _CLEAN


@app.get("/demo/clean")
def clean_demo(n: int = 10, offset: int = 0, model: str = "3b"):
    """Compare ALS vs SASRec vs chosen reranker on clean 1+100 test rows."""
    use_3b = str(model).lower() != "2b"
    d = _load_clean_demo(use_3b=use_3b)
    if d.get("error"):
        return {"ok": False, "error": d["error"]}
    import numpy as _np
    n = max(1, min(int(n), 50))
    offset = max(0, min(int(offset), d["n"] - n))
    sas = _np.asarray(d["sas"][offset:offset + n], dtype=_np.float32)
    als = _np.asarray(d["als"][offset:offset + n], dtype=_np.float32)
    sb = _np.asarray(d["sbert"][offset:offset + n], dtype=_np.float32) if d.get("sbert") is not None else None
    hist = d["hist"][offset:offset + n] if d.get("hist") is not None else None
    rerank = d["score_fn"](d["model"], sas, als, hist_len=hist, sbert_scores=sb)
    model_name = d.get("model_name") or ("listwise_mlp_3b_sbert" if use_3b else "listwise_mlp_10ep")
    rows = []
    hits = {"ALS": 0, "SASRec": 0, model_name: 0}
    cands = d.get("cands")
    for i in range(n):
        r_sas = int((sas[i, 1:] > sas[i, 0]).sum())
        r_als = int((als[i, 1:] > als[i, 0]).sum())
        r_demo = int((rerank[i, 1:] > rerank[i, 0]).sum())
        top_demo = _np.argsort(-rerank[i])[:10].tolist()  # candidate ids (0=ground truth)
        prods = d.get("products") or []
        row_cands = cands[offset + i] if cands is not None else None
        top_products = []
        for cid in top_demo:
            item_idx_1b = int(row_cands[cid]) if row_cands is not None and cid < len(row_cands) else None
            item_idx = (item_idx_1b - 1) if item_idx_1b is not None else None  # 0-based for metadata lookup
            if item_idx is not None:
                meta = get_item_metadata(item_idx)
            else:
                meta = prods[cid] if cid < len(prods) else {"candidate": cid, "name": f"Sản phẩm #{cid}", "category": "Product", "brand": "", "price": "", "image": ""}
            top_products.append({**meta, "name": meta.get("name") or meta.get("title", ""), "image": meta.get("image") or meta.get("image_url", ""), "candidate": cid, "item_idx": item_idx_1b, "rank": len(top_products) + 1, "is_ground_truth": cid == 0})
        gt_item_idx = int(row_cands[0]) if row_cands is not None else None
        rows.append({
            "row": offset + i,
            "gt_item_idx": gt_item_idx,
            "gt_rank_sasrec": r_sas,
            "gt_rank_als": r_als,
            "gt_rank_demo_model": r_demo,
            "hit@10_sasrec": r_sas < 10,
            "hit@10_als": r_als < 10,
            "hit@10_demo_model": r_demo < 10,
            "top10_demo_candidates": top_demo,
            "top10_products": top_products,
            "gt_candidate": 0,
        })
        hits["SASRec"] += int(r_sas < 10)
        hits["ALS"] += int(r_als < 10)
        hits[model_name] += int(r_demo < 10)
    return {
        "ok": True,
        "demo_model": model_name,
        "baselines": ["ALS", "SASRec"],
        "n": n,
        "offset": offset,
        "total_test_rows": d["n"],
        "hit@10_counts": hits,
        "rows": rows,
    }


# Serve built frontend if present
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
