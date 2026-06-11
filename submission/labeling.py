"""Optional adaptive-labeling acquisition function: diversity sampling.

The platform calls `acquisition_function` once per candidate, in a single pass,
with no view of the full candidate list. We therefore accumulate state on
module-level variables. Each candidate is mapped to its nearest offline k-means
centroid (fit on the public training set); we score a candidate higher the fewer
times its cluster has already been seen this round, so the revealed top-K spread
across distinct regions of input space instead of clustering in one spot. Spread
labels make the Platt calibrator in model.py see both easy and hard items, which
is exactly what a 1-D calibrator needs to estimate slope and bias.

If centroids are unavailable we fall back to online farthest-point sampling,
which achieves the same diversity goal without any pre-fit state.

Returns a finite native float on every call; any exception/NaN would make the
platform discard the round's scores and fall back to uniform random selection.
"""
from __future__ import annotations

import os
import threading
from collections import Counter

import numpy as np

from ncf_arch import to_context_text, subject_text, item_text

_HERE = os.path.dirname(os.path.abspath(__file__))
_ART = os.path.join(_HERE, "artifacts")
_SMOKE = os.environ.get("NCF_SMOKE", "") == "1"

CFG = {"encoder_name": "sentence-transformers/all-mpnet-base-v2"}


def _acq_text(inp: dict) -> str:
    """Fixed function of all four fields; identical offline and at test time."""
    return (
        f"{to_context_text(inp)}\n"
        f"Subject: {subject_text(inp)}\n"
        f"Item: {item_text(inp)}"
    )


# --------------------------------------------------------------------------- #
# Encoder (shares the offline hash stub used by model.py for smoke tests)      #
# --------------------------------------------------------------------------- #
def _build_encoder():
    if _SMOKE:
        from model import _HashEncoder  # reuse the deterministic stub

        return _HashEncoder(dim=768)
    # Reuse the encoder already loaded by model.py when possible, so the
    # container holds one sentence-transformer instead of two.
    try:
        from model import ENCODER as _shared

        return _shared
    except Exception:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(CFG["encoder_name"])


ENCODER = _build_encoder()

_centroids_path = os.path.join(_ART, "centroids.npy")
CENTROIDS = np.load(_centroids_path) if os.path.exists(_centroids_path) else None

_lock = threading.Lock()
_seen = Counter()          # cluster -> count (k-means mode)
_pool: list = []           # previously seen vectors (farthest-point mode)


def _encode(inp: dict) -> np.ndarray:
    v = ENCODER.encode(_acq_text(inp), convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(v, dtype=np.float32).ravel()


def acquisition_function(input: dict) -> float:
    try:
        x = _encode(input)
        with _lock:
            if CENTROIDS is not None:
                c = int(np.argmin(np.linalg.norm(CENTROIDS - x, axis=1)))
                _seen[c] += 1
                return float(-_seen[c])  # first-in-cluster scores highest (-1)
            # Online farthest-point fallback.
            if not _pool:
                _pool.append(x)
                return 0.0
            d = min(float(np.linalg.norm(x - p)) for p in _pool)
            _pool.append(x)
            return d
    except Exception:
        # Must stay finite; returning a constant => platform breaks ties at random.
        return 0.0
