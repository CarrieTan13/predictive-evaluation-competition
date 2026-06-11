"""Offline: fit k-means centroids for the diversity acquisition function.

Writes submission/artifacts/centroids.npy, consumed by submission/labeling.py.
Uses the SAME `_acq_text` template as labeling.py so train/test geometry match.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SUB = os.path.join(_ROOT, "submission")
_ART = os.path.join(_SUB, "artifacts")
sys.path.insert(0, _SUB)
sys.path.insert(0, _HERE)

from labeling import _acq_text  # noqa: E402  (single source of truth for the template)
from data_loader import load_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max-benchmarks", type=int, default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--encoder", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--clusters", type=int, default=64)
    ap.add_argument("--sample", type=int, default=100_000, help="rows to embed for k-means")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(_ART, exist_ok=True)
    df = load_frame(
        backend=args.backend, max_benchmarks=args.max_benchmarks,
        max_items_per_benchmark=args.max_items, max_rows=args.max_rows,
    )
    if len(df) > args.sample:
        df = df.sample(args.sample, random_state=args.seed)

    texts = [_acq_text(r) for r in df.to_dict("records")]

    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    encoder = SentenceTransformer(args.encoder)
    X = encoder.encode(texts, batch_size=256, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
    km = KMeans(n_clusters=args.clusters, n_init=10, random_state=args.seed).fit(X)
    np.save(os.path.join(_ART, "centroids.npy"), km.cluster_centers_.astype(np.float32))
    print(f"[centroids] wrote {args.clusters} centroids to {_ART}/centroids.npy")


if __name__ == "__main__":
    main()
