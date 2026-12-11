"""make coach: the reference for the demo's milk-or-pouring hints (latte.coach).

For every photo in data/own_test with both raters' scores it crops the cup the
way the good / not-good model does, segments the milk, measures the handcrafted
features and checks the trace (latte.coach.trace_problem). On the cleanly
traced photos it computes, per rule in src/latte/coach.yaml, the Spearman rho
with the team's mean score and the threshold (worst quarter), and marks the rule
"used" only if rho has the expected sign and |rho| >= coach.min_rho.

Writes:
  models/coach.json                   thresholds and reference values the demo reads (numbers only)
  results/tables/X5_coach.csv         one row per rule: area, direction, rho, p, n, used, threshold
  results/tables/X5_coach_photos.csv  one row per photo: trace check, features, mean score

These rho values are exploratory: about 21 photos from fewer cups, ten features,
no correction for multiple tests. The demo says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

from latte.coach import coach_params, fit_reference, load_rules, reference_path, trace_photo, trace_problem
from latte.features import MODEL_FEATURES
from latte.inference import as_ingested
from latte.io import DEFAULT_CONFIG, cfg_path, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    params = coach_params(cfg)
    rules = load_rules()

    scores = pd.read_csv(cfg_path(cfg, "own_test_scores"), dtype={"dev_id": str})
    raters = [c for c in ("score_A", "score_B") if c in scores.columns]
    scores[raters] = scores[raters].apply(pd.to_numeric, errors="coerce")
    scores = scores.dropna(subset=raters)
    scores["mean_score"] = scores[raters].mean(axis=1)
    folder = cfg_path(cfg, "own_test")

    rows = []
    for dev_id, mean_score in zip(scores.dev_id, scores.mean_score):
        path = folder / f"{dev_id}.jpg"
        if not path.exists():
            continue
        t = trace_photo(as_ingested(path), cfg)
        problem = trace_problem(t, float(params["max_edge_touch"]))
        rows.append({"dev_id": dev_id, "mean_score": float(mean_score), "how": t.how,
                     "edge_touch": round(t.edge_touch, 4), "clean": problem is None, "problem": problem or "",
                     **{f: t.features.get(f, np.nan) for f in MODEL_FEATURES}})
    if not rows:
        print("ERROR: no scored photos found in data/own_test", file=sys.stderr)
        return 1
    photos = pd.DataFrame(rows)
    clean = photos[photos.clean]
    good = float((cfg.get("external") or {}).get("good_threshold", 6))
    print(f"{len(photos)} scored photos; {len(clean)} traced cleanly "
          f"({int((clean.mean_score >= good).sum())} of them scored good).")
    if len(clean) < 8:
        print("ERROR: fewer than 8 cleanly traced photos; no reference written.", file=sys.stderr)
        return 1

    ref_rules = fit_reference(clean, rules, params)
    tables = cfg_path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([{"rule": k, "area": v["area"], "bad": v["bad"], "rho": v["rho"], "p": v["p"], "n": v["n"],
                             "used": v["used"], "threshold": v["threshold"]} for k, v in ref_rules.items()])
    summary.to_csv(tables / "X5_coach.csv", index=False, float_format="%.4f")
    photos.to_csv(tables / "X5_coach_photos.csv", index=False, float_format="%.4f")

    out = {"made": date.today().isoformat(), "photos": int(len(photos)), "clean_photos": int(len(clean)),
           "clean_good": int((clean.mean_score >= good).sum()), "raters": raters,
           "params": {k: params[k] for k in ("ring_px", "max_edge_touch", "bad_quantile", "min_rho")},
           "rules": ref_rules}
    path = reference_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")

    for _, r in summary.iterrows():
        rho = "  n/a" if pd.isna(r.rho) else f"{r.rho:+.2f}"
        print(f"  {r.rule:20s} {r.area:8s} bad={r.bad:4s} rho={rho}  {'used' if r.used else 'not used'}")
    print(f"wrote {path.relative_to(cfg['_root'])}, results/tables/X5_coach.csv and X5_coach_photos.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
