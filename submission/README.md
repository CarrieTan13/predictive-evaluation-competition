# Submission package — content-based NCF

This directory is what gets zipped and uploaded to Codabench.

## Files
| File | Required | Purpose |
|------|----------|---------|
| `model.py` | yes | `predict(input, labeled=None) -> float`. Loads encoder + head at import. |
| `labeling.py` | optional | `acquisition_function(input) -> float`. Diversity (k-means) sampling. |
| `ncf_arch.py` | yes | Shared MLP head + feature templates (imported by `model.py` and the trainer). |
| `calibration.py` | yes | Platt scaling + clamping (pure numpy). |
| `requirements.txt` | optional | Documents runtime deps. |
| `models.txt` | yes (for this model) | Declares the encoder repo so the platform pre-fetches it. |
| `artifacts/` | yes | Produced by training: `ncf_head.pt`, `subject_ability.json`, `centroids.npy`, `config.json`. |

## Build the artifacts (once, offline, with network + ideally a GPU)
From the repo root:
```bash
python training/train_model.py      # -> artifacts/ncf_head.pt, subject_ability.json, config.json
python training/fit_centroids.py    # -> artifacts/centroids.npy  (for labeling.py)
```
Then copy the produced `artifacts/` folder next to `model.py` (the trainer writes
it straight to `submission/artifacts/` by default).

## Smoke-test the runtime path with no network (deterministic hash encoder)
```bash
NCF_SMOKE=1 python ../training/smoke_test.py
```

## Zip for upload
```bash
cd submission
zip -r ../track1_submission.zip model.py labeling.py ncf_arch.py calibration.py \
    requirements.txt models.txt artifacts
```

## Notes
- Everything heavy is loaded at module scope, so the per-`predict` cost is one
  item encode (subject + context embeddings are cached / reused).
- `model.py` and `labeling.py` honour `NCF_SMOKE=1`, which swaps the real encoder
  for a deterministic hash stub so the full code path runs in a network-isolated
  sandbox. Never set this on the real leaderboard.
- No outbound network calls happen in `predict` / `acquisition_function`.
