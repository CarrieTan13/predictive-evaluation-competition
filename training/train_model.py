"""Offline trainer: fit the NCF head + subject-ability prior, write artifacts.

Run on your own machine or Modal (HuggingFace is blocked inside the Cowork
sandbox). Produces everything model.py needs:

    submission/artifacts/ncf_head.pt
    submission/artifacts/subject_ability.json
    submission/artifacts/config.json

Validation uses an ITEM-COLD-START split (held-out items never seen in training)
to mirror the leaderboard regime. The same split is reused by evaluate.py for the
report's tables, so train this first.

Example (subsampled, CPU-friendly smoke):
    python training/train_model.py --max-benchmarks 5 --max-items 400 --epochs 3
Full run (GPU recommended):
    python training/train_model.py --epochs 8 --batch-size 4096
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SUB = os.path.join(_ROOT, "submission")
_ART = os.path.join(_SUB, "artifacts")
sys.path.insert(0, _SUB)
sys.path.insert(0, _HERE)

from ncf_arch import NCFHead, build_features, save_head, to_context_text  # noqa: E402
from calibration import logit as _logit, clamp_prob  # noqa: E402
from data_loader import load_frame  # noqa: E402


# --------------------------------------------------------------------------- #
def encode_unique(encoder, texts, batch_size=256):
    """Encode each unique string once; return dict text -> np.float32 vector."""
    uniq = sorted(set(texts))
    vecs = encoder.encode(
        uniq, batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True,
    )
    return {t: v.astype(np.float32) for t, v in zip(uniq, vecs)}


def item_cold_split(df: pd.DataFrame, val_frac=0.15, seed=0):
    """Hold out whole items (by item_content) so val items are unseen in train."""
    rng = np.random.default_rng(seed)
    items = df["item_content"].unique()
    val_items = set(rng.choice(items, size=max(1, int(len(items) * val_frac)), replace=False))
    is_val = df["item_content"].isin(val_items)
    return df[~is_val].copy(), df[is_val].copy()


def subject_priors(train_df: pd.DataFrame, smoothing=5.0):
    """Empirical pass-rate per subject -> logit, with Laplace-style smoothing.

    Smoothing pulls low-count subjects toward the global mean so the prior does
    not over-commit. Computed on TRAIN ONLY to avoid leaking val labels.
    """
    glob = float(train_df["label"].mean())
    out = {}
    for subj, g in train_df.groupby("subject_content"):
        n, s = len(g), float(g["label"].sum())
        rate = (s + smoothing * glob) / (n + smoothing)
        out[subj] = float(_logit(np.array([rate]))[0])
    return out, glob


def build_matrix(df, emb, ctx_emb, prior_map, glob_logit, prior_beta):
    U = np.stack([emb[t] for t in df["subject_content"]])
    V = np.stack([emb[t] for t in df["item_content"]])
    W = np.stack([ctx_emb[c] for c in df["_ctx"]])
    pr = np.array(
        [prior_map.get(s, glob_logit) * prior_beta for s in df["subject_content"]],
        dtype=np.float32,
    ).reshape(-1, 1)
    y = df["label"].to_numpy(dtype=np.float32)
    return U.astype(np.float32), V.astype(np.float32), W.astype(np.float32), pr, y


def evaluate_logloss(head, loader, device, eps):
    head.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for u, v, w, pr, y in loader:
            feats = build_features(u.to(device), v.to(device), w.to(device), pr.to(device))
            p = torch.sigmoid(head(feats)).cpu().numpy()
            p = np.clip(p, eps, 1 - eps)
            yy = y.numpy()
            tot += -np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p))
            n += len(yy)
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max-benchmarks", type=int, default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--encoder", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--prior-beta", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(_ART, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device={device}")

    # 1. Data ---------------------------------------------------------------
    df = load_frame(
        backend=args.backend,
        max_benchmarks=args.max_benchmarks,
        max_items_per_benchmark=args.max_items,
        max_rows=args.max_rows,
    )
    df["_ctx"] = df.apply(lambda r: to_context_text(r.to_dict()), axis=1)
    print(f"[train] rows={len(df)} subjects={df.subject_content.nunique()} "
          f"items={df.item_content.nunique()} pos_rate={df.label.mean():.4f}")

    train_df, val_df = item_cold_split(df, args.val_frac, args.seed)
    print(f"[train] train_rows={len(train_df)} val_rows={len(val_df)} (item-cold split)")

    # 2. Subject priors (train only) ---------------------------------------
    prior_map, glob = subject_priors(train_df)
    glob_logit = float(_logit(np.array([glob]))[0])

    # 3. Embeddings (encode each unique string once) -----------------------
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.encoder, device=device)
    all_text = list(df["subject_content"]) + list(df["item_content"])
    emb = encode_unique(encoder, all_text)
    ctx_emb = encode_unique(encoder, list(df["_ctx"]))
    emb_dim = encoder.get_sentence_embedding_dimension()

    def make_loader(d, shuffle):
        U, V, W, pr, y = build_matrix(d, emb, ctx_emb, prior_map, glob_logit, args.prior_beta)
        ds = TensorDataset(*[torch.from_numpy(a) for a in (U, V, W, pr, y)])
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(train_df, True)
    val_loader = make_loader(val_df, False)

    # 4. Train head ---------------------------------------------------------
    head = NCFHead(emb_dim=emb_dim, hidden=args.hidden, depth=args.depth).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val, best_state = float("inf"), None
    for ep in range(args.epochs):
        head.train()
        for u, v, w, pr, y in train_loader:
            feats = build_features(u.to(device), v.to(device), w.to(device), pr.to(device))
            loss = loss_fn(head(feats), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        vll = evaluate_logloss(head, val_loader, device, eps=1e-3)
        print(f"[train] epoch {ep+1}/{args.epochs}  val_logloss={vll:.4f}")
        if vll < best_val:
            best_val, best_state = vll, {k: t.cpu().clone() for k, t in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)

    # 5. Tune clamp epsilon on val -----------------------------------------
    best_eps, best_eps_ll = 1e-3, float("inf")
    for eps in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2):
        ll = evaluate_logloss(head, val_loader, device, eps=eps)
        if ll < best_eps_ll:
            best_eps_ll, best_eps = ll, eps
    print(f"[train] best clamp_eps={best_eps}  val_logloss={best_eps_ll:.4f}  "
          f"(val log-likelihood={-best_eps_ll:.4f})")

    # 6. Save artifacts -----------------------------------------------------
    save_head(head, os.path.join(_ART, "ncf_head.pt"))
    with open(os.path.join(_ART, "subject_ability.json"), "w") as fh:
        json.dump(prior_map, fh)
    cfg = {
        "encoder_name": args.encoder,
        "clamp_eps": best_eps,
        "prior_beta": args.prior_beta,
        "global_base_rate": glob,
        "max_calib_logodds": 8.0,
    }
    with open(os.path.join(_ART, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    # Persist val split + predictions for evaluate.py (report tables).
    val_df.to_parquet(os.path.join(_ART, "_val_split.parquet"))
    print(f"[train] wrote artifacts to {_ART}")
    print(f"[train] DONE. best val log-likelihood ~ {-best_eps_ll:.4f} (higher is better)")


if __name__ == "__main__":
    main()
