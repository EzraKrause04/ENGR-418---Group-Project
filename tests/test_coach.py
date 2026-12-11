"""latte.coach: milk-or-pouring hints on synthetic hearts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from latte.coach import (COACH_DEFAULTS, Hint, Trace, coach, edge_touch, fit_reference, headline_for, load_rules,
                         trace_problem)
from latte.features import extract_features
from latte.segment import lab
from synth import heart_crop


def make_trace(milk_mask: np.ndarray | None = None, how: str = "rim", **kw) -> Trace:
    rgb, D, M = heart_crop(**kw)
    M = (M if milk_mask is None else milk_mask).astype(bool)
    feats = extract_features(lab(rgb)[:, :, 0], M, D)
    return Trace(rgb, M, D.astype(bool), how, feats, edge_touch(M, D))


def reference(rules, **features) -> dict:
    """A reference where each named feature's threshold is given and the rule is used."""
    out = {}
    for name, thr in features.items():
        out[name] = {"bad": rules[name]["bad"], "area": rules[name]["area"], "threshold": thr, "used": True,
                     "values": [thr * 0.5, thr, thr * 1.5]}
    return {"rules": out}


def test_rules_file_is_valid():
    rules = load_rules()
    assert {"coverage", "n_components", "edge_sharpness"} <= set(rules)
    assert all(r["area"] in ("milk", "pouring", "either") for r in rules.values())


def test_edge_touch_low_for_heart_high_for_whole_surface():
    t = make_trace()
    assert t.edge_touch < COACH_DEFAULTS["max_edge_touch"]
    assert edge_touch(t.disk, t.disk) > 0.9  # milk mask = the whole disk


def test_untrusted_trace_gives_no_hints():
    rules = load_rules()
    ref = reference(rules, coverage=0.9)  # would flag every photo
    whole = make_trace()
    whole.milk = whole.disk.copy()
    whole.edge_touch = edge_touch(whole.milk, whole.disk)
    for t in (whole, make_trace(how="centre"), make_trace(milk_mask=np.zeros((512, 512), bool))):
        r = coach(t, ref, rules)
        assert r.status == "untrusted" and not r.hints and r.reason


def test_small_heart_is_a_pouring_hint():
    rules = load_rules()
    small, big = make_trace(heart_frac=0.3), make_trace(heart_frac=0.6)
    ref = reference(rules, coverage=(small.features["coverage"] + big.features["coverage"]) / 2)
    r = coach(small, ref, rules)
    assert r.status == "ok"
    assert [h.feature for h in r.hints] == ["coverage"] and r.hints[0].area == "pouring"
    assert r.headline == "Work on your pouring technique first."
    assert coach(big, ref, rules).hints == []


def test_blurry_edges_are_a_milk_hint():
    rules = load_rules()
    sharp, blurry = make_trace(), make_trace(blur=4)
    ref = reference(rules, edge_sharpness=(sharp.features["edge_sharpness"] + blurry.features["edge_sharpness"]) / 2)
    r = coach(blurry, ref, rules)
    assert [h.area for h in r.hints] == ["milk"] and r.headline == "Work on your milk first."


def test_unused_rules_are_never_shown():
    rules = load_rules()
    ref = reference(rules, coverage=0.9)
    ref["rules"]["coverage"]["used"] = False
    assert coach(make_trace(heart_frac=0.3), ref, rules).hints == []


def test_no_reference():
    assert coach(make_trace(), None).status == "no_reference"


def test_headline_mixed_and_empty():
    h = lambda a, w: Hint("f", a, "c", "t", w)  # noqa: E731
    assert headline_for([]).startswith("Nothing stands out")
    assert "pouring" in headline_for([h("pouring", 0.9), h("milk", 0.5)])
    assert "milk or the pouring" in headline_for([h("either", 0.9)])


def test_fit_reference_marks_direction():
    rules = load_rules()
    rng = np.random.default_rng(0)
    score = np.arange(20, dtype=float)
    table = pd.DataFrame({"mean_score": score,
                          "coverage": score + rng.normal(0, 1, 20),          # tracks the score: used
                          "n_components": score + rng.normal(0, 1, 20),      # wrong direction: not used
                          "edge_sharpness": rng.normal(0, 1, 20)})           # may or may not; just present
    ref = fit_reference(table, rules, COACH_DEFAULTS)
    assert ref["coverage"]["used"] and ref["coverage"]["rho"] > 0.8
    assert not ref["n_components"]["used"]
    assert ref["coverage"]["threshold"] == pytest.approx(table.coverage.quantile(0.25))
    assert ref["n_components"]["threshold"] == pytest.approx(table.n_components.quantile(0.75))
    assert "texture_energy" not in ref  # not in the table
