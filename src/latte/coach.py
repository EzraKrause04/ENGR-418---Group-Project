"""Milk-or-pouring hints for one photo: rule-based, compared with the team's own cups.

Why rules and not a model: telling a milk problem from a pouring problem needs cups
whose cause is known (the planned thin / good / thick x on-time / late design), and
those were never poured. So the coach measures the handcrafted features on the
photo, compares each with the same feature on the team's own photos (``make
coach``), and names a likely cause when a feature is in the worst quarter of
those photos in its problem direction. Which features point at the milk and
which at the pouring is the team's judgement (``coach.yaml``), not something learned.

Only rules whose feature tracks the team's mean score in the expected direction
on the cleanly traced own photos are used, and no hint is given when the milk
outline can't be trusted: when it runs along the rim (it has caught the cup wall
or the whole surface), when no milk was found, or when the rim wasn't found.

    ref = load_reference(cfg)                  # models/coach.json from make coach
    trace = trace_photo(rgb, cfg)              # crop, masks, features, quality
    result = coach(trace, ref)                 # status, hints, headline
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import binary_erosion

from latte.features import extract_features, feature_params
from latte.goodmodel import cup_circle
from latte.io import cfg_path
from latte.preprocess import prepare_cfg
from latte.segment import lab, segment, segment_params

RULES_PATH = Path(__file__).with_name("coach.yaml")
REFERENCE_NAME = "coach.json"
COACH_DEFAULTS: dict[str, Any] = {
    "ring_px": 6,            # width of the band inside the rim used for the edge-touch check
    "max_edge_touch": 0.05,  # milk on more than this share of that band -> outline not trusted
    "bad_quantile": 0.25,    # flag a feature in the worst quarter of the reference photos
    "min_rho": 0.10,         # a rule is used only if |Spearman rho| >= this, in the expected direction
    "max_hints": 2,
}
AREAS = ("milk", "pouring", "either")


def coach_params(cfg: dict[str, Any] | None) -> dict[str, Any]:
    return {**COACH_DEFAULTS, **((cfg or {}).get("coach") or {})}


def load_rules(path: Path | None = None) -> dict[str, dict[str, str]]:
    """The rules in coach.yaml, checked: bad is low/high, area is milk/pouring/either, cause and tip given."""
    rules = (yaml.safe_load((path or RULES_PATH).read_text()) or {}).get("rules") or {}
    for name, r in rules.items():
        if r.get("bad") not in ("low", "high") or r.get("area") not in AREAS or not r.get("cause") or not r.get("tip"):
            raise ValueError(f"coach.yaml: rule {name!r} needs bad (low/high), area {AREAS}, cause and tip")
    return rules


def reference_path(cfg: dict[str, Any]) -> Path:
    return cfg_path(cfg, "models_dir") / REFERENCE_NAME


def load_reference(cfg: dict[str, Any]) -> dict[str, Any]:
    path = reference_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run make coach")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Measuring one photo
# ---------------------------------------------------------------------------


def edge_touch(M: np.ndarray, D: np.ndarray, ring_px: int = 6) -> float:
    """Share of the band ``ring_px`` wide just inside the disk edge that the milk mask covers.

    A latte-art heart sits inside the crema, so its outline rarely runs along
    the rim. A large value means the segmentation caught the cup wall, the
    saucer or the whole surface, and the features describe the wrong shape.
    """
    D = D.astype(bool)
    ring = D & ~binary_erosion(D, iterations=ring_px)
    return float((M.astype(bool) & ring).sum() / max(int(ring.sum()), 1))


@dataclass
class Trace:
    crop: np.ndarray            # 512 px masked crop the coach looked at
    milk: np.ndarray            # milk mask (bool)
    disk: np.ndarray            # analysis disk (bool)
    how: str                    # "rim" (detected) or "centre" (fallback disk)
    features: dict[str, float]
    edge_touch: float


def trace_photo(rgb: np.ndarray, cfg: dict[str, Any]) -> Trace:
    """Crop the cup the way the good / not-good model does, segment the milk and measure the features."""
    c, how = cup_circle(rgb, cfg)
    prep = prepare_cfg(rgb, c, cfg)
    M = segment(prep.crop, prep.mask, segment_params(cfg), int(cfg.get("seed", 42))).astype(bool)
    L = lab(prep.crop)[:, :, 0]
    feats = extract_features(L, M, prep.mask, feature_params(cfg))
    return Trace(prep.crop, M, prep.mask.astype(bool), how, feats,
                 edge_touch(M, prep.mask, int(coach_params(cfg)["ring_px"])))


def trace_problem(t: Trace, max_edge_touch: float) -> str | None:
    """Why this trace can't be trusted, or None if it can."""
    if t.how != "rim":
        return "the cup rim wasn't found"
    if not t.milk.any():
        return "no milk pattern was found"
    if t.edge_touch > max_edge_touch:
        return "the traced outline runs along the rim, so it probably caught the cup wall or the whole surface"
    return None


# ---------------------------------------------------------------------------
# Reference (make coach) and the hints
# ---------------------------------------------------------------------------


def fit_reference(table: Any, rules: dict[str, dict[str, str]], params: dict[str, Any],
                  score_col: str = "mean_score") -> dict[str, Any]:
    """Per-rule threshold and validity from the cleanly traced own photos.

    ``table`` (a DataFrame) has one row per clean photo: the features and the
    team's mean score. For each rule: Spearman rho with the score, whether the
    sign matches the rule's direction with |rho| >= min_rho ("used"), and the
    threshold: the bad_quantile (low) or 1 - bad_quantile (high) quantile.
    """
    from scipy.stats import spearmanr

    q = float(params["bad_quantile"])
    out: dict[str, Any] = {}
    for name, r in rules.items():
        if name not in table.columns:
            continue
        sub = table[[name, score_col]].dropna()
        n = len(sub)
        rho, p = (spearmanr(sub[name], sub[score_col]) if n >= 3 and sub[name].nunique() > 1 else (np.nan, np.nan))
        expected = 1 if r["bad"] == "low" else -1  # low is bad -> higher feature, higher score
        used = bool(np.isfinite(rho) and np.sign(rho) == expected and abs(rho) >= float(params["min_rho"]))
        thr = float(sub[name].quantile(q if r["bad"] == "low" else 1 - q)) if n else float("nan")
        out[name] = {"bad": r["bad"], "area": r["area"], "threshold": thr, "rho": None if not np.isfinite(rho) else float(rho),
                     "p": None if not np.isfinite(p) else float(p), "n": int(n), "used": used,
                     "values": sorted(float(v) for v in sub[name])}
    return out


@dataclass
class Hint:
    feature: str
    area: str
    cause: str
    tip: str
    worse_than: float  # share of the reference photos this one is worse than (0-1)


@dataclass
class CoachResult:
    status: str                  # "ok" | "untrusted" | "no_reference"
    headline: str
    hints: list[Hint] = field(default_factory=list)
    reason: str = ""


RETAKE = "Retake it straight down, with the whole cup rim in frame and the cup filling most of the photo."


def _worse_than(value: float, values: list[float], bad: str) -> float:
    v = np.asarray(values, float)
    if not len(v):
        return 0.0
    return float((v > value).mean() if bad == "low" else (v < value).mean())


def headline_for(hints: list[Hint]) -> str:
    areas = {h.area for h in hints}
    if not hints:
        return "Nothing stands out compared with our own cups."
    if areas == {"pouring"}:
        return "Work on your pouring technique first."
    if areas == {"milk"}:
        return "Work on your milk first."
    first = hints[0].area
    if first == "either":
        return "Could be the milk or the pouring: start with the tip below."
    return f"Start with your {'pouring' if first == 'pouring' else 'milk'}, then the rest."


def coach(t: Trace, reference: dict[str, Any] | None, rules: dict[str, dict[str, str]] | None = None,
          params: dict[str, Any] | None = None) -> CoachResult:
    """Hints for one traced photo: the worst (at most max_hints) used rules past their threshold."""
    params = {**COACH_DEFAULTS, **(params or {})}
    rules = rules if rules is not None else load_rules()
    if not reference:
        return CoachResult("no_reference", "No milk / pouring hints: run make coach first.")
    problem = trace_problem(t, float(params["max_edge_touch"]))
    if problem:
        return CoachResult("untrusted", "Couldn't trace the heart reliably, so there are no milk / pouring hints.",
                           reason=f"{problem[0].upper()}{problem[1:]}. {RETAKE}")
    hints = []
    for name, ref in reference.get("rules", {}).items():
        r = rules.get(name)
        v = t.features.get(name, float("nan"))
        if not (r and ref.get("used") and np.isfinite(v) and np.isfinite(ref.get("threshold", np.nan))):
            continue
        past = v < ref["threshold"] if r["bad"] == "low" else v > ref["threshold"]
        if past:
            hints.append(Hint(name, r["area"], r["cause"], r["tip"], _worse_than(v, ref["values"], r["bad"])))
    hints.sort(key=lambda h: -h.worse_than)
    hints = hints[: int(params["max_hints"])]
    return CoachResult("ok", headline_for(hints), hints)
