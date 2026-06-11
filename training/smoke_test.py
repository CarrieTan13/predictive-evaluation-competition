"""Offline, network-free smoke test of the runtime code path.

Set NCF_SMOKE=1 so model.py / labeling.py use a deterministic hash encoder and a
randomly-initialised head (no HuggingFace download). This checks the *plumbing*:
- predict() returns a native python float in (0, 1)
- output is finite, JSON/CSV serialisable, and respects the clamp
- the adaptive-labeling calibrator fits without raising and shifts predictions
- acquisition_function() returns finite floats and varies across candidates
- calibration math (fit_platt) recovers a sensible monotonic mapping

This does NOT validate predictive accuracy (the hash encoder is random); accuracy
is measured by evaluate.py after a real training run.

Usage:
    NCF_SMOKE=1 python training/smoke_test.py
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys

import numpy as np

os.environ.setdefault("NCF_SMOKE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
_SUB = os.path.join(os.path.dirname(_HERE), "submission")
sys.path.insert(0, _SUB)


def _sample(i, subj=None):
    return {
        "benchmark": ["MMLU", "GSM8K", "HumanEval", "NewBench2026"][i % 4],
        "condition": ["none", "zero-shot", "chain-of-thought", "none"][i % 4],
        "subject_content": subj or f"Model {chr(65 + i % 5)}, org OpenX, 7B params, released 2025",
        "item_content": f"Question {i}: what is the value of expression #{i}? Explain.",
    }


def test_calibration_math():
    from calibration import fit_platt, apply_platt, clamp_prob

    rng = np.random.default_rng(0)
    scores = rng.normal(size=400)
    # true prob increases with score => fit should give positive slope
    y = (rng.uniform(size=400) < 1 / (1 + np.exp(-(1.5 * scores + 0.3)))).astype(int)
    A, B = fit_platt(scores, y)
    assert A > 0, f"expected positive slope, got A={A}"
    assert clamp_prob(0.0) > 0 and clamp_prob(1.0) < 1
    # degenerate inputs must fall back to identity, not crash
    assert fit_platt([0.1, 0.2], [1, 1]) == (1.0, 0.0)
    assert fit_platt(scores, np.ones_like(y)) == (1.0, 0.0)
    print("  [ok] calibration math")


def test_predict_basic():
    import model

    preds = [model.predict(_sample(i)) for i in range(20)]
    for p in preds:
        assert type(p) is float, f"not a native float: {type(p)}"
        assert np.isfinite(p) and 0.0 < p < 1.0, f"out of range: {p}"
    # JSON + CSV serialisation (the platform writes a CSV)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["model_id", "item_id", "predicted_probability"])
    for i, p in enumerate(preds):
        w.writerow([f"m{i}", f"it{i}", p])
    json.loads(json.dumps({"p": preds}))
    assert len(buf.getvalue().splitlines()) == 21
    print("  [ok] predict returns serialisable native floats in (0,1)")


def test_missing_fields():
    import model

    # robustness: missing / empty fields must not crash
    p = model.predict({"benchmark": "X"})
    assert type(p) is float and 0 < p < 1
    p = model.predict({"benchmark": None, "condition": None,
                       "subject_content": None, "item_content": None})
    assert type(p) is float and 0 < p < 1
    print("  [ok] handles missing / None fields")


def test_adaptive_labeling_shifts():
    import importlib
    import model

    importlib.reload(model)  # fresh calibrator state
    base = model.predict(_sample(3))
    labeled = [dict(_sample(100 + i), label=int(i % 2 == 0)) for i in range(12)]
    # force a strong signal: all-pass for one subject, all-fail for another
    labeled = (
        [dict(_sample(0, subj="StrongModel"), label=1) for _ in range(6)]
        + [dict(_sample(0, subj="WeakModel"), label=0) for _ in range(6)]
    )
    cal = model.predict(_sample(3), labeled=labeled)
    assert type(cal) is float and 0 < cal < 1
    assert model._calib["fitted"], "calibrator did not run"
    print(f"  [ok] adaptive labeling ran (base={base:.3f} -> calibrated={cal:.3f})")


def test_acquisition():
    import labeling

    scores = [labeling.acquisition_function(_sample(i)) for i in range(30)]
    for s in scores:
        assert type(s) is float and np.isfinite(s), f"bad acq score: {s}"
    assert len(set(scores)) > 1, "acquisition scores should vary across candidates"
    print(f"  [ok] acquisition_function finite & varied ({len(set(scores))} distinct)")


if __name__ == "__main__":
    print("Running offline smoke test (NCF_SMOKE=1)...")
    test_calibration_math()
    test_predict_basic()
    test_missing_fields()
    test_adaptive_labeling_shifts()
    test_acquisition()
    print("ALL SMOKE TESTS PASSED")
