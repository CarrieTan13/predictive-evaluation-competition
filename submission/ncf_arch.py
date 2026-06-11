"""Shared model architecture and feature templates.

This module is the single source of truth for (a) how the four text fields are
turned into a context string, (b) the MLP head architecture, and (c) the feature
vector fed to that head. It is imported by BOTH the offline trainer
(`training/train_model.py`) and the runtime submission (`model.py`) so the two can
never drift out of sync -- a very common source of silent leaderboard bugs.

Keep this file inside the submission ZIP.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# Text templates                                                              #
# --------------------------------------------------------------------------- #
# `to_text` must be byte-for-byte identical at train and test time, otherwise the
# context embeddings the head was trained on will not match what it sees at
# inference. Do not "improve" this without retraining.

def to_context_text(inp: dict) -> str:
    """Benchmark + condition rendered as a short context string.

    Only benchmark/condition go here; subject_content and item_content are
    embedded on their own so the head can model their interaction directly.
    """
    benchmark = (inp.get("benchmark") or "none").strip()
    condition = (inp.get("condition") or "none").strip()
    if condition == "":
        condition = "none"
    return f"Benchmark: {benchmark}\nCondition: {condition}"


def subject_text(inp: dict) -> str:
    return (inp.get("subject_content") or "").strip()


def item_text(inp: dict) -> str:
    return (inp.get("item_content") or "").strip()


# --------------------------------------------------------------------------- #
# Feature construction                                                         #
# --------------------------------------------------------------------------- #
# The head consumes a fixed-width vector built from three unit-normalised
# sentence embeddings (subject u, item v, context w) plus a scalar per-subject
# ability prior. We add an explicit interaction block (u*v) and a difference
# block (|u-v|) because a plain concatenation makes it hard for a small MLP to
# discover subject<->item matching; these handcrafted interactions are the
# standard NCF trick and measurably help the cold-start head.

#   features = [ u | v | u*v | |u-v| | w | prior_logit ]   length = 4*D + D + 1


def feature_dim(emb_dim: int) -> int:
    return 5 * emb_dim + 1


def build_features(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, prior_logit: torch.Tensor
) -> torch.Tensor:
    """Assemble the head input. All tensors are (B, D) except prior_logit (B, 1)."""
    inter = u * v
    diff = (u - v).abs()
    return torch.cat([u, v, inter, diff, w, prior_logit], dim=-1)


class NCFHead(nn.Module):
    """Small residual MLP that maps the feature vector to a single logit."""

    def __init__(self, emb_dim: int, hidden: int = 512, depth: int = 3, p_drop: float = 0.1):
        super().__init__()
        self.emb_dim = emb_dim
        in_dim = feature_dim(emb_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(p_drop)
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(p_drop),
                )
                for _ in range(depth)
            ]
        )
        self.out = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(feats)
        for blk in self.blocks:
            h = h + blk(h)  # residual
        return self.out(h).squeeze(-1)  # (B,)


def save_head(head: NCFHead, path: str) -> None:
    """Persist architecture config + weights (portable across torch versions)."""
    torch.save(
        {
            "state_dict": head.state_dict(),
            "config": {
                "emb_dim": head.emb_dim,
                "hidden": head.input_proj[0].out_features,
                "depth": len(head.blocks),
            },
        },
        path,
    )


def load_head(path: str, map_location="cpu") -> NCFHead:
    ckpt = torch.load(path, map_location=map_location)
    cfg = ckpt["config"]
    head = NCFHead(emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], depth=cfg["depth"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head
