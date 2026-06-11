"""Load the public training data into a uniform long-format frame.

The competition's runtime gives predict() four TEXT fields
(benchmark, condition, subject_content, item_content). The training data must
therefore expose the same text. Two backends are supported and auto-detected:

  Backend A  (preferred)  -- `torch_measure.datasets`
      The canonical loader from the dataset card. Each benchmark payload carries
      `data` (subjects x items responses), `subject_ids`, `item_ids`,
      `item_contents`, and optional `subject_metadata`. This is the only backend
      that reliably provides item *text*, which the content model needs.

  Backend B  (fallback)   -- `datasets.load_dataset("aims-foundations/measurement-db")`
      Used only if the loaded rows already contain `subject_content` and
      `item_content` columns (matches the handbook's worked-example schema). The
      currently-served snapshot is keyed by hashed IDs, so this backend is a
      convenience for future/text-bearing snapshots.

Both backends yield rows shaped like a runtime `input` dict plus a `label`:
    {benchmark, condition, subject_content, item_content, label, subject_id}

Run `python training/data_loader.py --peek` to print a few rows and the backend
that was selected.
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, Iterator, List, Optional

import pandas as pd

HF_DATASET = "aims-foundations/measurement-db"


# --------------------------------------------------------------------------- #
# Subject metadata -> descriptive text                                        #
# --------------------------------------------------------------------------- #
def render_subject(subject_id: str, meta: Optional[dict]) -> str:
    """Turn whatever per-subject metadata exists into a stable description string.

    Test subjects are all seen in training, so the exact wording matters less
    than being *consistent*: the same subject must render to the same string at
    train and test time. The platform supplies subject_content directly at test
    time, so here we just need a faithful, deterministic description.
    """
    if not meta:
        return str(subject_id)
    fields = []
    for key in (
        "name",
        "display_name",
        "organization",
        "developer",
        "family",
        "n_parameters",
        "num_parameters",
        "size",
        "release_date",
        "training_recipe",
    ):
        if key in meta and meta[key] not in (None, ""):
            fields.append(f"{key.replace('_', ' ')}: {meta[key]}")
    desc = ", ".join(fields)
    return desc if desc else str(subject_id)


# --------------------------------------------------------------------------- #
# Backend A: torch_measure                                                    #
# --------------------------------------------------------------------------- #
def _iter_torch_measure(
    max_benchmarks: Optional[int] = None,
    max_items_per_benchmark: Optional[int] = None,
) -> Iterator[Dict]:
    from torch_measure.datasets import list_datasets, load  # type: ignore

    names = list_datasets()
    if max_benchmarks:
        names = names[:max_benchmarks]
    for name in names:
        try:
            rm = load(name)
        except Exception as exc:  # noqa: BLE001
            print(f"[data_loader] skip {name}: {exc}")
            continue

        data = rm.data  # (S, I) tensor of {0,1} (+ possibly NaN for missing)
        subject_ids = list(rm.subject_ids)
        item_ids = list(rm.item_ids)
        item_contents = list(getattr(rm, "item_contents", []) or [])
        subj_meta = getattr(rm, "subject_metadata", None) or {}

        n_items = len(item_ids)
        if max_items_per_benchmark:
            n_items = min(n_items, max_items_per_benchmark)

        subj_text = {
            sid: render_subject(sid, subj_meta.get(sid) if isinstance(subj_meta, dict) else None)
            for sid in subject_ids
        }

        for si, sid in enumerate(subject_ids):
            row = data[si]
            for ii in range(n_items):
                val = float(row[ii])
                if val != val:  # NaN -> unobserved cell, skip
                    continue
                content = item_contents[ii] if ii < len(item_contents) else item_ids[ii]
                yield {
                    "benchmark": name,
                    "condition": "none",
                    "subject_content": subj_text[sid],
                    "item_content": str(content),
                    "label": int(round(val)),
                    "subject_id": str(sid),
                }


# --------------------------------------------------------------------------- #
# Backend B: HF long-format with text columns                                 #
# --------------------------------------------------------------------------- #
def _iter_hf_text(max_rows: Optional[int] = None) -> Optional[Iterator[Dict]]:
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(HF_DATASET, split="train")
    cols = set(ds.column_names)
    if not ({"subject_content", "item_content"} <= cols):
        return None  # this snapshot is ID-keyed; use Backend A instead

    def gen():
        for i, ex in enumerate(ds):
            if max_rows and i >= max_rows:
                break
            cond = ex.get("condition") or ex.get("test_condition") or "none"
            cond = "none" if cond in (None, "", "null") else str(cond)
            label = ex.get("label", ex.get("response"))
            if label is None or (isinstance(label, float) and label != label):
                continue
            yield {
                "benchmark": str(ex.get("benchmark") or ex.get("benchmark_id") or "none"),
                "condition": cond,
                "subject_content": str(ex["subject_content"]),
                "item_content": str(ex["item_content"]),
                "label": int(round(float(label))),
                "subject_id": str(ex.get("subject_id", ex["subject_content"])),
            }

    return gen()


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #
def iter_rows(
    backend: str = "auto",
    max_benchmarks: Optional[int] = None,
    max_items_per_benchmark: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> Iterator[Dict]:
    """Yield uniform training rows. backend in {auto, torch_measure, hf}."""
    if backend in ("auto", "hf"):
        try:
            gen = _iter_hf_text(max_rows=max_rows)
            if gen is not None:
                print("[data_loader] using HF text backend")
                yield from gen
                return
            if backend == "hf":
                raise RuntimeError("HF snapshot has no text columns; use torch_measure")
        except Exception as exc:  # noqa: BLE001
            if backend == "hf":
                raise
            print(f"[data_loader] HF backend unavailable ({exc}); trying torch_measure")

    print("[data_loader] using torch_measure backend")
    yield from _iter_torch_measure(max_benchmarks, max_items_per_benchmark)


def load_frame(backend: str = "auto", **kwargs) -> pd.DataFrame:
    rows: List[Dict] = list(iter_rows(backend=backend, **kwargs))
    if not rows:
        raise RuntimeError(
            "No rows loaded. Check that torch_measure is installed and HuggingFace "
            "is reachable (it is blocked inside the Cowork sandbox — run this on "
            "your own machine or Modal)."
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--peek", action="store_true", help="print a few rows and exit")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max-benchmarks", type=int, default=2)
    ap.add_argument("--max-items", type=int, default=50)
    args = ap.parse_args()

    df = load_frame(
        backend=args.backend,
        max_benchmarks=args.max_benchmarks,
        max_items_per_benchmark=args.max_items,
    )
    print(f"rows={len(df)}  subjects={df.subject_id.nunique()}  benchmarks={df.benchmark.nunique()}")
    print(df.head(5).to_string())
    print("label mean:", round(df.label.mean(), 4))
