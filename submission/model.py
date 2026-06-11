"""Codabench submission entry point: content-based neural collaborative filter.

Pipeline (all loaded ONCE at container start, never inside predict):
  1. A frozen sentence-transformer encodes subject_content, item_content and a
     benchmark/condition context string into unit-norm vectors.
  2. A small residual MLP head (trained offline, see training/train_model.py)
     maps [u, v, u*v, |u-v|, w, prior] -> logit -> probability.
  3. A per-subject ability prior (empirical logit from the training matrix) is
     fed in as a scalar feature; test subjects are all seen in training, so this
     is a strong, cheap signal that complements the cold-start item side.
  4. When the adaptive-labeling channel reveals a few ground-truth labels, we fit
     a 1-D Platt calibrator on them (once per round) and pass every subsequent
     score through it before returning.

Cold-start by construction: subjects AND items are represented purely by their
text, so brand-new items / benchmarks get a sensible probability with no
matrix-completion state to fit.

Network isolation: the encoder is declared in models.txt and pre-fetched by the
platform into the local HF cache; nothing here makes an outbound call.
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

import numpy as np
import torch

from ncf_arch import (
    NCFHead,
    build_features,
    load_head,
    subject_text,
    item_text,
    to_context_text,
)
from calibration import fit_platt, apply_platt, clamp_prob, logit as _logit

# --------------------------------------------------------------------------- #
# Paths / config                                                              #
# --------------------------------------------------------------------------- #
_HERE = os.path.dirname(os.path.abspath(__file__))
_ART = os.path.join(_HERE, "artifacts")

_DEF_CFG = {
    "encoder_name": "sentence-transformers/all-mpnet-base-v2",
    "clamp_eps": 1e-3,
    "prior_beta": 1.0,          # weight on the empirical subject prior fed to MLP
    "global_base_rate": 0.5,    # fallback for an unseen subject
    "max_calib_logodds": 8.0,   # guard against runaway Platt slopes
}


def _load_json(name, default):
    path = os.path.join(_ART, name)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return default


CFG = {**_DEF_CFG, **_load_json("config.json", {})}
# subject_content string -> empirical logit of pass-rate (clamped)
SUBJECT_PRIOR = _load_json("subject_ability.json", {})

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_SMOKE = os.environ.get("NCF_SMOKE", "") == "1"

# --------------------------------------------------------------------------- #
# Encoder (real sentence-transformer, or a deterministic hash stub offline)    #
# --------------------------------------------------------------------------- #


class _HashEncoder:
    """Deterministic offline stand-in for the sentence encoder.

    Lets the full predict() path (MLP forward + calibration + serialization) run
    in a network-isolated sandbox for smoke testing. NEVER used on the real
    leaderboard -- there the genuine all-mpnet encoder is loaded below.
    """

    def __init__(self, dim: int = 768):
        self.dim = dim

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, text, convert_to_numpy=True, normalize_embeddings=True, **_):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = abs(hash(t)) % (2**32)
            out[i] = np.random.default_rng(seed).standard_normal(self.dim)
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return out[0] if single else out


def _build_encoder():
    if _SMOKE:
        return _HashEncoder(dim=768)
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(CFG["encoder_name"], device=DEVICE)


ENCODER = _build_encoder()
EMB_DIM = ENCODER.get_sentence_embedding_dimension()

# Head: load trained weights, or a random head in smoke mode so tests can run.
_head_path = os.path.join(_ART, "ncf_head.pt")
if os.path.exists(_head_path):
    HEAD = load_head(_head_path, map_location=DEVICE).to(DEVICE)
elif _SMOKE:
    HEAD = NCFHead(emb_dim=EMB_DIM).to(DEVICE)
    HEAD.eval()
else:  # pragma: no cover - real runs must ship artifacts
    raise FileNotFoundError(
        f"Missing trained head at {_head_path}. Run training/train_model.py first."
    )

# --------------------------------------------------------------------------- #
# Encoding cache                                                              #
# --------------------------------------------------------------------------- #
# Subjects (254 of them) repeat across thousands of items, so caching their
# embeddings turns most calls into a single item encode. Items are mostly unique.


@lru_cache(maxsize=100_000)
def _encode_cached(text: str) -> tuple:
    vec = ENCODER.encode(
        text if text else " ",
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return tuple(np.asarray(vec, dtype=np.float32).tolist())


def _emb(text: str) -> torch.Tensor:
    arr = np.asarray(_encode_cached(text), dtype=np.float32)
    return torch.from_numpy(arr).to(DEVICE).unsqueeze(0)  # (1, D)


def _prior_logit(subject: str) -> float:
    if subject in SUBJECT_PRIOR:
        return float(SUBJECT_PRIOR[subject]) * float(CFG["prior_beta"])
    base = float(CFG["global_base_rate"])
    return float(_logit(np.array([base]))[0]) * float(CFG["prior_beta"])


# --------------------------------------------------------------------------- #
# Adaptive-labeling calibration (fit once per round)                          #
# --------------------------------------------------------------------------- #
_calib = {"A": 1.0, "B": 0.0, "fitted": False}
_calib_lock = threading.Lock()


def _raw_logit(inp: dict) -> float:
    u = _emb(subject_text(inp))
    v = _emb(item_text(inp))
    w = _emb(to_context_text(inp))
    prior = torch.tensor([[_prior_logit(subject_text(inp))]], dtype=torch.float32, device=DEVICE)
    feats = build_features(u, v, w, prior)
    with torch.no_grad():
        return float(HEAD(feats).item())


def _maybe_fit_calibrator(labeled):
    if _calib["fitted"] or not labeled:
        return
    with _calib_lock:
        if _calib["fitted"]:
            return
        scores, ys = [], []
        for d in labeled:
            if d is None or "label" not in d:
                continue
            try:
                scores.append(_raw_logit(d))
                ys.append(int(d["label"]))
            except Exception:
                continue
        if len(scores) >= 3 and len(set(ys)) == 2:
            A, B = fit_platt(scores, ys)
            cap = float(CFG["max_calib_logodds"])
            # Sanity guard: reject pathological slopes from tiny samples.
            if abs(A) <= cap and np.isfinite(A) and np.isfinite(B):
                _calib.update(A=A, B=B)
        _calib["fitted"] = True  # only attempt once per round


# --------------------------------------------------------------------------- #
# Required entry point                                                        #
# --------------------------------------------------------------------------- #


def predict(input: dict, labeled: list | None = None) -> float:
    """Probability in [0, 1] that the subject passes this item."""
    _maybe_fit_calibrator(labeled)
    try:
        raw = _raw_logit(input)
    except Exception:
        # Never crash a round: fall back to the subject prior / global base rate.
        raw = _prior_logit(subject_text(input))

    if _calib["fitted"] and (_calib["A"] != 1.0 or _calib["B"] != 0.0):
        p = apply_platt(raw, _calib["A"], _calib["B"])
    else:
        p = float(1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30))))

    return clamp_prob(p, eps=float(CFG["clamp_eps"]))
