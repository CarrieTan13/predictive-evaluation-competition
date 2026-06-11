"""Platt scaling (1-D logistic calibration) and probability clamping.

Pure-numpy so it has no heavy dependencies and is trivially unit-testable
without the sentence encoder. Used at test time to fold the adaptive-labeling
budget into the model's raw scores.
"""
from __future__ import annotations

import numpy as np

__all__ = ["fit_platt", "apply_platt", "clamp_prob", "logit", "sigmoid"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(p, eps: float = 1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_platt(scores, labels, l2: float = 1e-3, iters: int = 200):
    """Fit p = sigmoid(A * score + B) by L2-regularised Newton steps.

    `scores` are the model's pre-calibration logits (any real number).
    Returns (A, B). Falls back to the identity transform (A=1, B=0) when there
    are too few labels or only one class is present -- in those cases there is
    nothing to learn and we must not overfit a handful of points.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()

    if scores.size < 3 or labels.min() == labels.max():
        return 1.0, 0.0

    # Standardise scores for conditioning; undo afterwards so (A, B) apply to raw.
    mu, sd = scores.mean(), scores.std() + 1e-8
    z = (scores - mu) / sd

    a, b = 1.0, 0.0
    for _ in range(iters):
        p = sigmoid(a * z + b)
        w = np.clip(p * (1.0 - p), 1e-6, None)
        g_a = np.dot(z, (p - labels)) + l2 * a
        g_b = np.sum(p - labels)
        h_aa = np.dot(z * z, w) + l2
        h_ab = np.dot(z, w)
        h_bb = np.sum(w)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (h_aa * g_b - h_ab * g_a) / det
        a -= da
        b -= db
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            break

    # Map back to raw-score scale: a*z + b = (a/sd)*score + (b - a*mu/sd)
    A = a / sd
    B = b - a * mu / sd
    if not (np.isfinite(A) and np.isfinite(B)):
        return 1.0, 0.0
    return float(A), float(B)


def apply_platt(score, A: float, B: float) -> float:
    return float(sigmoid(A * np.asarray(score, dtype=np.float64) + B))


def clamp_prob(p: float, eps: float = 1e-3) -> float:
    """Keep probabilities away from {0,1}; log-loss punishes confident misses."""
    return float(min(1.0 - eps, max(eps, p)))
