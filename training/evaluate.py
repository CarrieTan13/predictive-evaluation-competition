"""Generate the report's numbers and figures from the trained artifacts.

Computes the held-out (item-cold) validation metrics for a ladder of model
variants -- all derived from the single trained head, so this runs in one pass
with no retraining:

    1. Constant base rate          (no model)
    2. Subject ability prior only  (Stage-1 lookup baseline)
    3. Full content NCF            (uncalibrated)
    4. Full NCF + Platt calib via RANDOM adaptive labels
    5. Full NCF + Platt calib via DIVERSITY (k-means) adaptive labels

Primary metric is mean log-likelihood (higher is better == negative log-loss);
AUC-ROC is reported as a secondary debug metric. Outputs:

    report/results/metrics.json
    report/results/metrics_table.tex      (\\input-ed by report.tex)
    report/results/ablation_table.tex
    report/figures/reliability.png
    report/figures/perf_by_benchmark.png

Run after train_model.py (it reuses artifacts/_val_split.parquet).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SUB = os.path.join(_ROOT, "submission")
_ART = os.path.join(_SUB, "artifacts")
_RES = os.path.join(_ROOT, "report", "results")
_FIG = os.path.join(_ROOT, "report", "figures")
sys.path.insert(0, _SUB)
sys.path.insert(0, _HERE)

from ncf_arch import NCFHead, build_features, load_head, to_context_text  # noqa: E402
from calibration import fit_platt, apply_platt, clamp_prob, logit as _logit, sigmoid  # noqa: E402


def log_likelihood(y, p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc_roc(y, p):
    # Rank-based AUC (Mann-Whitney); avoids a sklearn dependency.
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg = {i: (csum[i] - counts[i] + 1 + csum[i]) / 2.0 for i in range(len(counts))}
    ranks = np.array([avg[i] for i in inv])
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def main():
    os.makedirs(_RES, exist_ok=True)
    os.makedirs(_FIG, exist_ok=True)

    cfg = json.load(open(os.path.join(_ART, "config.json")))
    priors = json.load(open(os.path.join(_ART, "subject_ability.json")))
    glob = float(cfg["global_base_rate"])
    glob_logit = float(_logit(np.array([glob]))[0])
    eps = float(cfg["clamp_eps"])
    beta = float(cfg["prior_beta"])

    val = pd.read_parquet(os.path.join(_ART, "_val_split.parquet"))
    val["_ctx"] = val.apply(lambda r: to_context_text(r.to_dict()), axis=1)
    y = val["label"].to_numpy(dtype=np.float32)

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(cfg["encoder_name"], device=device)
    head = load_head(os.path.join(_ART, "ncf_head.pt"), map_location=device).to(device)

    def enc_unique(texts):
        uniq = sorted(set(texts))
        v = enc.encode(uniq, batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
        return {t: vv.astype(np.float32) for t, vv in zip(uniq, v)}

    emb = enc_unique(list(val["subject_content"]) + list(val["item_content"]))
    ctx = enc_unique(list(val["_ctx"]))

    U = torch.tensor(np.stack([emb[t] for t in val["subject_content"]]), device=device)
    V = torch.tensor(np.stack([emb[t] for t in val["item_content"]]), device=device)
    W = torch.tensor(np.stack([ctx[c] for c in val["_ctx"]]), device=device)
    prior_arr = np.array([priors.get(s, glob_logit) * beta for s in val["subject_content"]],
                         dtype=np.float32)
    PR = torch.tensor(prior_arr.reshape(-1, 1), device=device)

    with torch.no_grad():
        raw_logit = head(build_features(U, V, W, PR)).cpu().numpy()
    p_full = sigmoid(raw_logit)

    # ---- variants ---------------------------------------------------------
    results = {}
    p_const = np.full_like(y, glob)
    results["Constant base rate"] = (log_likelihood(y, p_const, eps), auc_roc(y, p_const))

    p_prior = sigmoid(prior_arr)
    results["Subject prior only"] = (log_likelihood(y, p_prior, eps), auc_roc(y, p_prior))

    results["Content NCF (uncalibrated)"] = (log_likelihood(y, p_full, eps), auc_roc(y, p_full))

    # ---- adaptive-labeling simulation (Platt) -----------------------------
    rng = np.random.default_rng(0)
    K = 5
    benches = val["benchmark"].to_numpy()

    def simulate(select):
        pool_idx, eval_mask = [], np.ones(len(val), dtype=bool)
        for b in np.unique(benches):
            idx = np.where(benches == b)[0]
            chosen = select(idx)
            pool_idx.extend(chosen)
            eval_mask[chosen] = False
        pool_idx = np.array(pool_idx, dtype=int)
        if len(pool_idx) >= 3 and len(set(y[pool_idx])) == 2:
            A, B = fit_platt(raw_logit[pool_idx], y[pool_idx])
        else:
            A, B = 1.0, 0.0
        p_cal = sigmoid(A * raw_logit + B)
        return (log_likelihood(y[eval_mask], p_cal[eval_mask], eps),
                auc_roc(y[eval_mask], p_cal[eval_mask]))

    def pick_random(idx):
        return list(rng.choice(idx, size=min(K, len(idx)), replace=False))

    def pick_diverse(idx):
        # farthest-point coverage within the benchmark, in embedding space
        sub = V.cpu().numpy()[idx]
        chosen = [int(idx[0])]
        seen = [sub[0]]
        while len(chosen) < min(K, len(idx)):
            d = np.array([min(np.linalg.norm(sub[j] - s) for s in seen) for j in range(len(idx))])
            j = int(np.argmax(d))
            if idx[j] in chosen:
                break
            chosen.append(int(idx[j])); seen.append(sub[j])
        return chosen

    results["NCF + Platt (random labels)"] = simulate(pick_random)
    results["NCF + Platt (diversity labels)"] = simulate(pick_diverse)

    # ---- write metrics ----------------------------------------------------
    payload = {k: {"log_likelihood": v[0], "auc_roc": v[1]} for k, v in results.items()}
    json.dump(payload, open(os.path.join(_RES, "metrics.json"), "w"), indent=2)

    def fmt(v):
        return f"{v:.4f}" if v == v else "--"

    main_rows = "\n".join(
        f"{k} & {fmt(v[0])} & {fmt(v[1])} \\\\" for k, v in results.items()
    )
    with open(os.path.join(_RES, "metrics_table.tex"), "w") as fh:
        fh.write(
            "\\begin{tabular}{lcc}\n\\toprule\n"
            "Method & Log-likelihood $\\uparrow$ & AUC-ROC $\\uparrow$ \\\\\n\\midrule\n"
            f"{main_rows}\n\\bottomrule\n\\end{tabular}\n"
        )

    # ablation table = same numbers framed as deltas over the prior baseline
    base = results["Subject prior only"][0]
    abl_rows = "\n".join(
        f"{k} & {fmt(v[0])} & {fmt(v[0]-base):+.4f} \\\\" for k, v in results.items()
    )
    with open(os.path.join(_RES, "ablation_table.tex"), "w") as fh:
        fh.write(
            "\\begin{tabular}{lcc}\n\\toprule\n"
            "Variant & Log-likelihood $\\uparrow$ & $\\Delta$ vs prior \\\\\n\\midrule\n"
            f"{abl_rows}\n\\bottomrule\n\\end{tabular}\n"
        )

    # ---- figures ----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # reliability diagram (uncalibrated full model)
        bins = np.linspace(0, 1, 11)
        bid = np.digitize(p_full, bins) - 1
        xs, ys = [], []
        for b in range(10):
            m = bid == b
            if m.sum() > 0:
                xs.append(p_full[m].mean()); ys.append(y[m].mean())
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.plot(xs, ys, "o-", color="#1f4e79")
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical pass rate")
        ax.set_title("Reliability (val, item-cold)")
        fig.tight_layout(); fig.savefig(os.path.join(_FIG, "reliability.png"), dpi=150)
        plt.close(fig)

        # per-benchmark log-likelihood (top 12 by support)
        dfm = val.copy(); dfm["p"] = p_full; dfm["y"] = y
        agg = []
        for b, g in dfm.groupby("benchmark"):
            agg.append((b, len(g), log_likelihood(g["y"].values, g["p"].values, eps)))
        agg = sorted(agg, key=lambda t: -t[1])[:12]
        labels = [a[0][:14] for a in agg]; vals = [a[2] for a in agg]
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        ax.barh(range(len(vals)), vals, color="#1f4e79")
        ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis(); ax.set_xlabel("Log-likelihood $\\uparrow$")
        ax.set_title("Per-benchmark performance (top 12 by support)")
        fig.tight_layout(); fig.savefig(os.path.join(_FIG, "perf_by_benchmark.png"), dpi=150)
        plt.close(fig)
        print("[eval] wrote figures to", _FIG)
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] figures skipped ({exc}); install matplotlib to enable")

    print("[eval] wrote tables + metrics to", _RES)
    for k, v in results.items():
        print(f"    {k:38s}  LL={v[0]:.4f}  AUC={v[1]:.4f}")


if __name__ == "__main__":
    main()
