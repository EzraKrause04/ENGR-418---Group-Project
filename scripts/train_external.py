"""Good / not-good heart classifier on the Roboflow "latte-art-hearts" set.

    make devset SRC=~/Downloads/latte-art-hearts.v1i.folder.zip \\
        ARGS="--replace --keep-scores --exclude-list configs/dev_exclude.txt"
    make train-ext                  # embeddings (cached), nested CV, permutation test, final model

The students decided on 2026-12-02 to train on this set, with "good" defined as
the set's own score of at least ``external.good_threshold`` (default 6 of 10).
Those scores come from one unknown rater, not from our rubric.

Method:

- **Input:** the whole photo, not a rim crop. The set's photos are mostly taken
  at an angle and were stretched to 640 x 640 by Roboflow, so rim detection
  is unreliable on them (low confidence on 61 of 72).
- **Features:** DINOv2 embeddings of the photo (the model in ``embed.model``),
  averaged over ``embed.rotations``. Cached by image hash in the dev folder.
- **Near-duplicates:** photos whose embeddings have cosine similarity of at least
  ``external.dup_cosine`` are put in one group, and groups never straddle a
  train/test split (otherwise the same cup would be in both).
- **Model:** standardise, then logistic regression with balanced class
  weights. C is chosen by an inner stratified group k-fold over
  ``grids.logreg_C``.
- **Evaluation:** outer stratified group k-fold (``external.outer_folds``),
  repeated ``external.repeats`` times with different splits. The headline
  estimate uses each photo's out-of-fold P(good) averaged over the repeats,
  with a 95% bootstrap CI for that same estimate (resampling whole duplicate
  groups). The mean and SD of the per-repeat metrics are reported alongside.
  Chance is 0.5 for both balanced accuracy and ROC AUC.
- **Permutation test:** the tested statistic is the mean balanced accuracy
  over the first ``external.perm_repeats`` repeats. Each of the
  ``external.permutations`` null runs computes the same statistic, with the
  same split seeds, on shuffled labels. p = (1 + #{null >= observed}) / (1 + n).
- **Final model:** fit on every image -> ``models/external_good.joblib``
  (gitignored).

Outputs: results/tables/X1_external_good.csv (metrics), X1_external_oof.csv
(per image), results/figures/X1_external.png, results/external_good.json.
The images are gitignored, so ``make repro`` can't rerun this; it isn't part of
``make all``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from latte.embed import embed_params, load_embedder, rotation_average
from latte.io import DEFAULT_CONFIG, _atomic_write_csv, cfg_path, load_config, load_rgb

EXTERNAL_DEFAULTS = {"name": "latte-art-hearts", "good_threshold": 6, "outer_folds": 5, "inner_folds": 3,
                     "repeats": 10, "permutations": 100, "perm_repeats": 3, "dup_cosine": 0.93, "bootstrap_n": 2000}


def ext_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**EXTERNAL_DEFAULTS, **(cfg.get("external") or {})}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_set(folder: Path, threshold: int) -> pd.DataFrame:
    """One row per image that has a score: dev_id, path, score, good (0/1)."""
    scores_p = folder / "SCORES.csv"
    if not scores_p.exists():
        raise FileNotFoundError(
            f"{scores_p} not found. Import the set with scores first:\n"
            "  make devset SRC=<export.zip> ARGS=\"--replace --keep-scores --exclude-list configs/dev_exclude.txt\"")
    s = pd.read_csv(scores_p, dtype={"dev_id": str})
    s["path"] = [folder / f"{d}.jpg" for d in s["dev_id"]]
    missing = [d for d, p in zip(s["dev_id"], s["path"]) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) in SCORES.csv are missing: {', '.join(missing[:5])}")
    s["score"] = s["score"].astype(int)
    s["good"] = (s["score"] >= threshold).astype(int)
    return s.sort_values("dev_id").reset_index(drop=True)


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def embeddings(df: pd.DataFrame, folder: Path, cfg: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Whole-photo embeddings, cached in folder/emb_<model>.npz by image hash. Returns (X, model used).

    The cache only ever holds vectors from one model. If it was written by the
    fallback model, the configured model is tried again and, if it loads, every
    photo is re-embedded.
    """
    p = embed_params(cfg)
    rotations = [int(r) for r in p["rotations"]]
    tag = f"{p['model']}{'' if p['pretrained'] else '_random'}_rot{'-'.join(map(str, rotations))}"
    cache_p = folder / f"emb_{tag.replace('/', '_')}.npz"
    hashes = [file_hash(Path(q)) for q in df["path"]]
    cache: dict[str, np.ndarray] = {}
    used = cached_model = str(p["model"])
    if cache_p.exists():
        with np.load(cache_p, allow_pickle=False) as z:
            cached_model = str(z["model"])
            if cached_model == str(p["model"]):  # a cache from the fallback model is redone with the real one
                cache = dict(zip(z["hashes"].tolist(), z["emb"]))
    todo = [i for i, h in enumerate(hashes) if h not in cache]
    if todo:
        import torch

        if int(p.get("threads") or 0) > 0:
            torch.set_num_threads(int(p["threads"]))
        torch.manual_seed(int(cfg["seed"]))
        emb = load_embedder(p)
        if emb.fell_back:
            print(f"NOTE: {p['model']} unavailable ({emb.error}); using {emb.name}.")
        used = emb.name
        if emb.name != cached_model:  # never mix vectors from two models
            cache = {}
        todo = [i for i, h in enumerate(hashes) if h not in cache]
        print(f"Embedding {len(todo)} photo(s) with {emb.name} ...", flush=True)
        for i in todo:
            cache[hashes[i]] = rotation_average(emb, load_rgb(Path(df["path"][i])), rotations).astype(np.float32)
        keep = sorted(set(hashes))
        np.savez(cache_p, hashes=np.array(keep), emb=np.stack([cache[h] for h in keep]), model=np.array(used))
    return np.stack([cache[h] for h in hashes]).astype(np.float64), used


def duplicate_groups(X: np.ndarray, threshold: float) -> np.ndarray:
    """Connected components of the graph 'cosine similarity >= threshold'."""
    U = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)
    adj = (U @ U.T) >= threshold
    return connected_components(adj, directed=False)[1]


# ---------------------------------------------------------------------------
# Model and nested CV
# ---------------------------------------------------------------------------


def make_search(Cs: list[float], inner_folds: int, seed: int) -> GridSearchCV:
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])
    return GridSearchCV(pipe, {"clf__C": Cs}, cv=StratifiedGroupKFold(inner_folds, shuffle=True, random_state=seed),
                        scoring="balanced_accuracy")


def nested_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, Cs: list[float], outer: int, inner: int,
               seed: int) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold P(good) for one repeat, and the C chosen in each outer fold."""
    prob = np.full(len(y), np.nan)
    chosen = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(outer, shuffle=True, random_state=seed).split(X, y, groups)):
        # Inner folds can't exceed the groups of either class in the training part.
        n_inner = max(2, min(inner, *(len(np.unique(groups[tr][y[tr] == c])) for c in (0, 1))))
        search = make_search(Cs, n_inner, seed + 1000 + k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X[tr], y[tr], groups=groups[tr])
        prob[te] = search.predict_proba(X[te])[:, 1]
        chosen.append(float(search.best_params_["clf__C"]))
    return prob, chosen


def metrics(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {"bal_acc": float(balanced_accuracy_score(y, pred)),
            "auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float("nan")}


def group_bootstrap(y: np.ndarray, prob: np.ndarray, groups: np.ndarray, n_boot: int, seed: int,
                    values: bool = False) -> dict[str, Any]:
    """95% percentile CIs of bal_acc and AUC, resampling duplicate groups (whole groups) with replacement.

    With values=True, returns the bootstrap values themselves instead of the CIs.
    """
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    vals = {"bal_acc": [], "auc": []}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        for k, v in metrics(y[idx], prob[idx]).items():
            vals[k].append(v)
    if values:
        return {k: np.asarray(v) for k, v in vals.items()}
    return {k: tuple(np.quantile(v, [0.025, 0.975]).tolist()) if v else (np.nan, np.nan) for k, v in vals.items()}


def run(cfg: dict[str, Any], quick: bool = False) -> int:
    ep, seed = ext_params(cfg), int(cfg["seed"])
    if quick:
        ep = {**ep, "repeats": 2, "permutations": 20, "perm_repeats": 1, "bootstrap_n": 200}
    folder = cfg_path(cfg, "dev_external") / ep["name"]
    try:
        df = load_set(folder, int(ep["good_threshold"]))
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    y = df["good"].to_numpy()
    n_good, n_bad = int(y.sum()), int(len(y) - y.sum())
    if min(n_good, n_bad) < int(ep["outer_folds"]):
        print(f"ERROR: need at least {ep['outer_folds']} images in each class; have {n_good} good, {n_bad} not.",
              file=sys.stderr)
        return 1

    X, model_used = embeddings(df, folder, cfg)
    groups = duplicate_groups(X, float(ep["dup_cosine"]))
    n_groups = len(np.unique(groups))
    print(f"{len(df)} photos: {n_good} good (score >= {ep['good_threshold']}), {n_bad} not; "
          f"{n_groups} groups after merging near-duplicates (cosine >= {ep['dup_cosine']}).")
    Cs = [float(c) for c in cfg["grids"]["logreg_C"]]
    outer, inner = int(ep["outer_folds"]), int(ep["inner_folds"])
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    if min(per_class) < outer:
        print(f"ERROR: after merging near-duplicates there are {per_class[1]} good and {per_class[0]} not-good "
              f"groups; outer CV needs at least {outer} of each. Raise external.dup_cosine or lower outer_folds.",
              file=sys.stderr)
        return 1

    probs, per_rep, chosen = [], [], []
    for r in range(int(ep["repeats"])):
        prob, c = nested_oof(X, y, groups, Cs, outer, inner, seed + r)
        probs.append(prob)
        per_rep.append(metrics(y, prob))
        chosen += c
    rep = pd.DataFrame(per_rep)
    mean_prob = np.mean(probs, axis=0)
    ci = group_bootstrap(y, mean_prob, groups, int(ep["bootstrap_n"]), seed)

    est = metrics(y, mean_prob)  # the statistic the bootstrap CI is for

    # Permutation test: the tested statistic is the mean balanced accuracy over the first k repeats, and
    # each null run averages the same k repeats (same split seeds) on shuffled labels.
    k = min(int(ep["perm_repeats"]), len(per_rep))
    observed = float(rep["bal_acc"].iloc[:k].mean())
    rng = np.random.default_rng(seed)
    null = []
    for i in range(int(ep["permutations"])):
        y_perm = rng.permutation(y)
        null.append(float(np.mean([metrics(y_perm, nested_oof(X, y_perm, groups, Cs, outer, inner, seed + r)[0])
                                   ["bal_acc"] for r in range(k)])))
        if (i + 1) % 25 == 0:
            print(f"  permutations: {i + 1}/{ep['permutations']}", flush=True)
    null = np.asarray(null)
    p_value = float((1 + np.sum(null >= observed)) / (1 + len(null))) if len(null) else float("nan")
    rho = float(spearmanr(mean_prob, df["score"]).statistic)

    nan = np.nan
    table = pd.DataFrame([
        {"metric": "balanced accuracy", "estimate": est["bal_acc"], "ci_low": ci["bal_acc"][0],
         "ci_high": ci["bal_acc"][1], "per_repeat_mean": rep["bal_acc"].mean(),
         "per_repeat_sd": rep["bal_acc"].std(ddof=1), "chance": 0.5, "p_value": nan},
        {"metric": "ROC AUC", "estimate": est["auc"], "ci_low": ci["auc"][0], "ci_high": ci["auc"][1],
         "per_repeat_mean": rep["auc"].mean(), "per_repeat_sd": rep["auc"].std(ddof=1), "chance": 0.5,
         "p_value": nan},
        {"metric": "Spearman(P(good), score)", "estimate": rho, "ci_low": nan, "ci_high": nan,
         "per_repeat_mean": nan, "per_repeat_sd": nan, "chance": 0.0, "p_value": nan},
        {"metric": f"permutation test: balanced accuracy, mean of {k} repeats", "estimate": observed,
         "ci_low": nan, "ci_high": nan, "per_repeat_mean": nan, "per_repeat_sd": nan,
         "chance": float(null.mean()) if len(null) else nan, "p_value": p_value},
    ])
    tables = cfg_path(cfg, "tables_dir")
    _atomic_write_csv(table.round(4), tables / "X1_external_good.csv")
    oof = df[["dev_id", "score", "good"]].assign(group=groups, p_good=mean_prob.round(4),
                                                 pred=(mean_prob >= 0.5).astype(int))
    _atomic_write_csv(oof, tables / "X1_external_oof.csv")

    final = make_search(Cs, max(2, min(inner, n_groups)), seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final.fit(X, y, groups=groups)
    models_dir = cfg_path(cfg, "models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final.best_estimator_, "embed_model": model_used,
                 "rotations": [int(r) for r in embed_params(cfg)["rotations"]],
                 "good_threshold": int(ep["good_threshold"]), "input": "whole photo"},
                models_dir / "external_good.joblib")

    record = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "dataset": ep["name"],
        "source": "https://universe.roboflow.com/home-r23oa/latte-art-hearts (CC BY 4.0)",
        "n": len(df), "n_good": n_good, "n_not": n_bad, "n_groups": n_groups, "embed_model": model_used,
        "params": {k: ep[k] for k in ("good_threshold", "outer_folds", "inner_folds", "repeats", "permutations",
                                      "perm_repeats", "dup_cosine", "bootstrap_n")},
        "logreg_C_grid": Cs, "C_chosen_counts": pd.Series(chosen).value_counts().sort_index().to_dict(),
        "final_C": float(final.best_params_["clf__C"]), "seed": seed, "quick": quick,
        "metrics": table.set_index("metric").to_dict(orient="index"),
        "null_bal_acc": {"mean": float(null.mean()) if len(null) else None,
                         "q95": float(np.quantile(null, 0.95)) if len(null) else None},
        "inputs_sha256": hashlib.sha256("".join(file_hash(Path(q)) for q in df["path"]).encode()
                                        + (folder / "SCORES.csv").read_bytes()).hexdigest(),
    }
    out_json = cfg_path(cfg, "tables_dir").parent / "external_good.json"
    out_json.write_text(json.dumps(_json_safe(record), indent=2, allow_nan=False) + "\n")
    figure(oof, cfg_path(cfg, "figures_dir") / "X1_external.png", int(ep["good_threshold"]))

    b, a = table.iloc[0], table.iloc[1]
    print(f"Out-of-fold P(good) averaged over {ep['repeats']} repeats: balanced accuracy {b['estimate']:.3f} "
          f"(95% CI {b['ci_low']:.3f}-{b['ci_high']:.3f}), ROC AUC {a['estimate']:.3f} "
          f"(95% CI {a['ci_low']:.3f}-{a['ci_high']:.3f}); chance 0.5.")
    print(f"Per repeat: balanced accuracy {b['per_repeat_mean']:.3f} (SD {b['per_repeat_sd']:.3f}), "
          f"ROC AUC {a['per_repeat_mean']:.3f} (SD {a['per_repeat_sd']:.3f}). "
          f"Spearman with the 1-10 score {rho:.3f}.")
    print(f"Permutation test: balanced accuracy {observed:.3f} (mean of {k} repeats) vs shuffled labels "
          f"(mean {np.mean(null) if len(null) else nan:.3f}); p = {p_value:.3g} (n = {len(null)}).")
    print(f"Wrote {tables / 'X1_external_good.csv'}, X1_external_oof.csv, figures/X1_external.png, "
          f"{out_json.name} and models/external_good.joblib.")
    return 0


def _json_safe(x: Any) -> Any:
    """NaN -> None, numpy scalars -> Python, dict keys -> str, so the record is strict JSON."""
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def figure(oof: pd.DataFrame, path: Path, threshold: int) -> None:
    """Out-of-fold P(good) against the set's 1-10 score."""
    from latte import plots

    plots.setup()
    fig, ax = plots.figure(2.4)
    rng = np.random.default_rng(0)
    for good, color in ((0, plots.SERIES[1]), (1, plots.SERIES[0])):
        d = oof[oof["good"] == good]
        ax.scatter(d["score"] + rng.uniform(-0.15, 0.15, len(d)), d["p_good"], s=10, color=color, alpha=0.8,
                   linewidths=0, label=("good" if good else "not good") + f" (n={len(d)})")
    ax.axhline(0.5, color="0.5", lw=0.6, ls="--")
    ax.axvline(threshold - 0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("Roboflow score (1-10)")
    ax.set_ylabel("Out-of-fold P(good)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    plots.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--quick", action="store_true", help="2 repeats, 20 permutations (a fast check)")
    args = ap.parse_args(argv)
    return run(load_config(args.config), args.quick)


if __name__ == "__main__":
    sys.exit(main())
