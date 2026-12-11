"""Good / not-good heart classifier on the Roboflow "latte-art-hearts" set.

    make devset SRC=~/Downloads/latte-art-hearts.v1i.folder.zip \\
        ARGS="--replace --keep-scores --exclude-list configs/dev_exclude.txt"
    make train-ext                  # embeddings (cached), nested CV, permutation test, final model

The students decided on 2026-12-02 to train on this set, with "good" defined as
the set's own score of at least ``external.good_threshold`` (default 6 of 10).
Those scores come from one unknown rater, not from our rubric.

Method:

- **Input:** the whole photo by default. With ``--crop`` (any mode), a 512 px
  masked crop of the cup's surface instead: the automatic rim when its edge
  support is at least ``external.crop_min_confidence`` (0.3), else a central
  disk of radius 40% of the shorter side. Crop outputs, caches and models get
  a ``_crop`` suffix; the crop cache and model record a hash of the crop
  settings. Near-duplicate groups always come from whole-photo embeddings,
  because crops of different cups look alike.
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
  same split seeds, on labels shuffled between whole near-duplicate groups.
  p = (1 + #{null >= observed}) / (1 + n).
- **Final model:** fit on every image -> ``models/external_good.joblib``
  (gitignored).

Own test photos (``make owntest SRC=<folder>``, then ``make test-ext``): the
saved model scores the team's photos in data/own_test against their 1-10
scores in labels/own_test_scores.csv (score_A, score_B; good = mean score of
at least the same threshold). They are never used to train this model
(models/external_good.joblib); make train-own trains a separate model on them
(below), so only make test-ext's numbers are a held-out test. Outputs
X1_owntest.csv, X1_owntest_preds.csv, figures/X1_owntest.png and
results/external_owntest.json. ``make train-ext`` also runs this at the end.

Combined training (``make train-own``): the Roboflow photos plus the team's
scored own photos (team scores only, never score_claude), with near-identical
photos grouped across both sets. Metrics are reported for all photos and for
each source, with a permutation test (labels shuffled between whole cups within
each source) for both. Outputs X2_combined.csv, X2_combined_oof.csv, figures/X2_combined_own.png,
results/external_combined.json and models/latte_good.joblib (kept apart from
external_good.joblib, so make test-ext still tests on unseen photos).

Own photos only (``make train-own ARGS=--own-only``, with or without --crop):
the same cross-validation on the team's scored photos alone (no Roboflow
photos), so the labels follow one definition of "good". Outputs X3_own*.csv,
figures/X3_own*_own.png, results/own_only*.json and models/own_good*.joblib.

The Roboflow photos with the team's own scores (``make devscores``, then
``external.rf_labels: team``): ``--dev-sheets`` writes
labels/dev_team_scores.csv (``paths.dev_team_scores``: number, dev_id,
score_A, score_B, in a shuffled order; ids and scores only, so it is committed
while the photos stay gitignored) and numbered score sheets in
results/qa/dev/scores/ (gitignored, they show the photos) that show only ids,
never the set's own scores. With ``rf_labels: team``, combined training uses the mean of the team's
scores for every Roboflow photo instead of the set's scores, refuses to run
while any is unscored, and its outputs and model get a ``_team`` suffix.

Predicting the score (``--regress``, with ``--with-own``): instead of the
good / not-good classifier, ``latte.goodmodel.ScoreModel`` learns the 1-10
score itself (standardise, then ridge regression; alpha chosen in the inner
folds over ``grids.score_ridge_alpha`` by out-of-fold squared error), and
P(good) comes from a balanced logistic fit on the inner out-of-fold predicted
scores. Chosen by the students on 2026-12-08 as the model for the demo and the
field test, before any field-test cup existed. The outer folds, repeats,
bootstrap and permutation test are unchanged (scores are shuffled between whole
cups); the out-of-fold table adds each photo's predicted score. Outputs get a
``_score`` suffix (X3_own_crop_score*.csv, own_only_crop_score.json) and the
model is models/own_score*.joblib (latte_score* with the Roboflow photos).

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
from latte.goodmodel import (EXTERNAL_DEFAULTS, SCORE_ALPHAS, ScoreModel, cache_tag, crop_key,  # noqa: F401
                             cup_crop, dev_team_scores_path, ext_params, file_sha)
from latte.io import DEFAULT_CONFIG, _atomic_write_csv, cfg_path, load_config, load_rgb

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


def team_dev_scores(cfg: dict[str, Any], folder: Path, ids: list[str]) -> tuple[pd.DataFrame, Path]:
    """The team's own scores for the Roboflow photos (score_A, score_B); blank rows added in a shuffled order."""
    path = dev_team_scores_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():  # first time: a fixed random order, so the file doesn't follow the set's score folders
        ids = [ids[i] for i in np.random.default_rng(int(cfg["seed"])).permutation(len(ids))]
        _atomic_write_csv(pd.DataFrame({"number": range(1, len(ids) + 1), "dev_id": ids, "score_A": "",
                                        "score_B": ""}), path)  # number = the number on the score sheets
    return own_scores(cfg, ids, path, set_name=f"{folder.name} (Roboflow)")


def dev_sheets(cfg: dict[str, Any]) -> int:
    """make devscores: the team's blind score file and numbered sheets for the Roboflow photos."""
    ep = ext_params(cfg)
    folder = cfg_path(cfg, "dev_external") / ep["name"]
    try:
        rf = load_set(folder, int(ep["good_threshold"]))
        s, path = team_dev_scores(cfg, folder, rf["dev_id"].tolist())
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    sheets = score_sheets(cfg, s, folder, sub="dev/scores")  # under results/qa/dev/: gitignored
    done = int(s["score_A"].notna().sum())
    print(f"{len(s)} Roboflow photos; {done} have score_A, {int(s['score_B'].notna().sum())} have score_B.")
    if sheets:
        print(f"Score sheets: {len(sheets)} in {sheets[0].parent} (numbered in the order of {path}).")
    print(f"Write each rater's 1-10 rubric score in {path} (score_A / score_B). Don't open SCORES.csv or "
          "MANIFEST.csv: they hold the set's own scores. Then set external.rf_labels: team and run make train-own.")
    return 0


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def embeddings(df: pd.DataFrame, folder: Path, cfg: dict[str, Any],
               crop: bool = False) -> tuple[np.ndarray, str, list[str]]:
    """Embeddings of each photo (or of its cup crop), cached in folder/emb_<model>[_crop].npz by image hash.

    Returns (X, model used, how each photo was cropped: "whole", "rim" or "centre").
    The cache only ever holds vectors from one model. If it was written by the
    fallback model, the configured model is tried again and, if it loads, every
    photo is re-embedded.
    """
    p = embed_params(cfg)
    rotations = [int(r) for r in p["rotations"]]
    cache_p = folder / f"emb_{cache_tag(cfg, crop)}.npz"
    hashes = [file_hash(Path(q)) for q in df["path"]]
    cache: dict[str, np.ndarray] = {}
    how: dict[str, str] = {}
    used = cached_model = str(p["model"])
    if cache_p.exists():
        with np.load(cache_p, allow_pickle=False) as z:
            cached_model = str(z["model"])
            if cached_model == str(p["model"]):  # a cache from the fallback model is redone with the real one
                cache = dict(zip(z["hashes"].tolist(), z["emb"]))
                how = dict(zip(z["hashes"].tolist(), z["how"].tolist())) if "how" in z.files else {}
    todo = [i for i, h in enumerate(hashes) if h not in cache or h not in how]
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
            cache, how = {}, {}
        todo = [i for i, h in enumerate(hashes) if h not in cache or h not in how]
        print(f"Embedding {len(todo)} photo(s){' (cup crops)' if crop else ''} with {emb.name} ...", flush=True)
        for i in todo:
            rgb = load_rgb(Path(df["path"][i]))
            img, how[hashes[i]] = cup_crop(rgb, cfg) if crop else (rgb, "whole")
            cache[hashes[i]] = rotation_average(emb, img, rotations).astype(np.float32)
        keep = sorted(set(hashes) | set(cache))
        np.savez(cache_p, hashes=np.array(keep), emb=np.stack([cache[h] for h in keep]),
                 how=np.array([how.get(h, "") for h in keep]), model=np.array(used))
    return np.stack([cache[h] for h in hashes]).astype(np.float64), used, [how[h] for h in hashes]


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


def nested_oof_score(X: np.ndarray, score: np.ndarray, threshold: int, groups: np.ndarray, alphas: list[float],
                     outer: int, inner: int, seed: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Out-of-fold P(good) and predicted score for one repeat of a ScoreModel, and the alpha chosen per fold.

    The outer folds are the same as nested_oof's (stratified on good, grouped by cup), so the two models are
    compared on identical splits.
    """
    y = (score >= threshold).astype(int)
    prob, pred = np.full(len(y), np.nan), np.full(len(y), np.nan)
    chosen = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(outer, shuffle=True, random_state=seed).split(X, y, groups)):
        m = ScoreModel(alphas, threshold, inner, seed + 1000 + k).fit(X[tr], score[tr], groups[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
        pred[te] = m.predict_score(X[te])
        chosen.append(m.alpha_)
    return prob, pred, chosen


def permute_by_group(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                     mask: np.ndarray | None = None) -> np.ndarray:
    """Shuffle labels between whole groups (cups), never between shots of one cup.

    Within ``mask``, the label vectors of groups of the same size are shuffled
    among those groups, so each group's internal structure and the class counts
    are kept. Photos outside ``mask`` keep their labels.
    """
    out = y.copy()
    m = np.ones(len(y), bool) if mask is None else mask
    members = {g: np.flatnonzero((groups == g) & m) for g in np.unique(groups[m])}
    by_size: dict[int, list] = {}
    for g, idx in members.items():
        by_size.setdefault(len(idx), []).append(g)
    for gs in by_size.values():
        order = rng.permutation(len(gs))
        for g_to, k in zip(gs, order):
            out[members[g_to]] = y[members[gs[k]]]
    return out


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


def crop_note(how: list[str]) -> str:
    c = pd.Series(how).value_counts()
    return "" if set(c.index) == {"whole"} else f" Cup crops: {int(c.get('rim', 0))} from the rim, " \
        f"{int(c.get('centre', 0))} central (rim not found)."


def run(cfg: dict[str, Any], quick: bool = False, crop: bool = False) -> int:
    ep, seed = ext_params(cfg), int(cfg["seed"])
    sfx = "_crop" if crop else ""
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

    X_whole, whole_used, _ = embeddings(df, folder, cfg)
    X, model_used, how = embeddings(df, folder, cfg, crop) if crop else (X_whole, whole_used, ["whole"] * len(df))
    if model_used != whole_used:
        print(f"ERROR: whole photos and crops were embedded with different models ({whole_used}, {model_used}); "
              "delete the emb_*.npz caches and run again online.", file=sys.stderr)
        return 1
    # Near-duplicates are found on whole photos: crops of different cups look alike.
    groups = duplicate_groups(X_whole, float(ep["dup_cosine"]))
    n_groups = len(np.unique(groups))
    print(f"{len(df)} photos: {n_good} good (score >= {ep['good_threshold']}), {n_bad} not; "
          f"{n_groups} groups after merging near-duplicates (cosine >= {ep['dup_cosine']}).{crop_note(how)}")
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
        y_perm = permute_by_group(y, groups, rng)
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
    _atomic_write_csv(table.round(4), tables / f"X1_external_good{sfx}.csv")
    oof = df[["dev_id", "score", "good"]].assign(group=groups, p_good=mean_prob.round(4),
                                                 pred=(mean_prob >= 0.5).astype(int))
    oof = oof.assign(input=how)
    _atomic_write_csv(oof, tables / f"X1_external_oof{sfx}.csv")

    final = make_search(Cs, max(2, min(inner, n_groups)), seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final.fit(X, y, groups=groups)
    models_dir = cfg_path(cfg, "models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    created = dt.datetime.now().isoformat(timespec="seconds")  # one timestamp for the model and its record
    bundle = {"pipeline": final.best_estimator_, "embed_model": model_used,
              "rotations": [int(r) for r in embed_params(cfg)["rotations"]],
              "good_threshold": int(ep["good_threshold"]), "input": "cup crop" if crop else "whole photo",
              "crop": crop, "crop_key": crop_key(cfg) if crop else None, "created": created}
    joblib.dump(bundle, models_dir / f"external_good{sfx}.joblib")

    record = {
        "created": created, "model_sha256": file_sha(models_dir / f"external_good{sfx}.joblib"),
        "dataset": ep["name"],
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
    record["input"] = "cup crop" if crop else "whole photo"
    record["crops"] = pd.Series(how).value_counts().to_dict()
    out_json = cfg_path(cfg, "tables_dir").parent / f"external_good{sfx}.json"
    out_json.write_text(json.dumps(_json_safe(record), indent=2, allow_nan=False) + "\n")
    figure(oof, cfg_path(cfg, "figures_dir") / f"X1_external{sfx}.png", int(ep["good_threshold"]))

    b, a = table.iloc[0], table.iloc[1]
    print(f"Out-of-fold P(good) averaged over {ep['repeats']} repeats: balanced accuracy {b['estimate']:.3f} "
          f"(95% CI {b['ci_low']:.3f}-{b['ci_high']:.3f}), ROC AUC {a['estimate']:.3f} "
          f"(95% CI {a['ci_low']:.3f}-{a['ci_high']:.3f}); chance 0.5.")
    print(f"Per repeat: balanced accuracy {b['per_repeat_mean']:.3f} (SD {b['per_repeat_sd']:.3f}), "
          f"ROC AUC {a['per_repeat_mean']:.3f} (SD {a['per_repeat_sd']:.3f}). "
          f"Spearman with the 1-10 score {rho:.3f}.")
    print(f"Permutation test: balanced accuracy {observed:.3f} (mean of {k} repeats) vs shuffled labels "
          f"(mean {np.mean(null) if len(null) else nan:.3f}); p = {p_value:.3g} (n = {len(null)}).")
    print(f"Wrote {tables / f'X1_external_good{sfx}.csv'}, X1_external_oof{sfx}.csv, "
          f"figures/X1_external{sfx}.png, {out_json.name} and models/external_good{sfx}.joblib.")
    return own_test(cfg, bundle)


# ---------------------------------------------------------------------------
# Test on the team's own photos (make test-ext)
# ---------------------------------------------------------------------------

SCORE_COLS = ["dev_id", "score_A", "score_B"]


def own_scores(cfg: dict[str, Any], ids: list[str], path: Path | None = None,
               set_name: str = "data/own_test") -> tuple[pd.DataFrame, Path]:
    """The own-photo scores, after adding a blank row for every photo that has none.

    Scores are whole numbers 1-10, one column per rater; blank = not scored yet.
    Rows for photos that are no longer in data/own_test stay in the file but are
    ignored. Raises ValueError for a malformed file or score. ``path`` and
    ``set_name`` let the field test (scripts/field_test.py) use its own file.
    """
    path = path or cfg_path(cfg, "own_test_scores")
    if path.exists():
        s = None
        for enc in ("utf-8-sig", "cp1252", "mac_roman"):  # spreadsheets save in different encodings
            try:
                s = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        s.columns = [str(c).strip() for c in s.columns]
        if any(c not in s.columns for c in SCORE_COLS):
            raise ValueError(f"{path} needs the columns {', '.join(SCORE_COLS)}")
        s = s.apply(lambda col: col.astype(str).str.strip())
        s = s[s["dev_id"] != ""].reset_index(drop=True)  # blank rows left by a spreadsheet
    else:
        s = pd.DataFrame(columns=SCORE_COLS)
    orphans = sorted(set(s["dev_id"]) - set(ids))
    if orphans:
        print(f"NOTE: {len(orphans)} row(s) in {path.name} match no photo in {set_name} and are ignored: "
              f"{', '.join(orphans[:3])}{' ...' if len(orphans) > 3 else ''}")
    if s["dev_id"].duplicated().any():
        raise ValueError(f"{path}: {s.loc[s['dev_id'].duplicated(), 'dev_id'].iloc[0]} appears twice")
    new = [i for i in ids if i not in set(s["dev_id"])]
    if new:
        add = pd.DataFrame({c: "" for c in s.columns}, index=range(len(new)))
        add["dev_id"] = new
        s = pd.concat([s, add], ignore_index=True)
        _atomic_write_csv(s, path)
    s = s[s["dev_id"].isin(ids)].copy()
    for c in ("score_A", "score_B", "score_claude"):
        if c not in s.columns:
            continue
        v = s[c].astype(str).str.strip()
        num = pd.to_numeric(v.mask(v == ""), errors="coerce")  # "8.0" from a spreadsheet is fine
        bad = v[(v != "") & ~(num.notna() & (num == num.round()) & num.between(1, 10))]
        if len(bad):
            raise ValueError(f"{path}: {c} must be a whole number from 1 to 10, or blank; "
                             f"got {bad.iloc[0]!r} for {s.loc[bad.index[0], 'dev_id']}")
        s[c] = num
    return s.reset_index(drop=True), path


def load_bundle(cfg: dict[str, Any], crop: bool = False) -> dict[str, Any] | None:
    path = cfg_path(cfg, "models_dir") / f"external_good{'_crop' if crop else ''}.joblib"
    return joblib.load(path) if path.exists() else None


def score_sheets(cfg: dict[str, Any], s: pd.DataFrame, folder: Path, sub: str = "own") -> list[Path]:
    """results/qa/<sub>/score_sheet_NN.jpg: each unscored photo with its id, in the scores file's order."""
    from PIL import Image, ImageDraw, ImageFont

    out_dir = cfg_path(cfg, "qa_dir") / sub
    for old in out_dir.glob("score_sheet_*.jpg"):
        old.unlink()
    todo = s[s[["score_A", "score_B"]].isna().any(axis=1)]["dev_id"].tolist()
    if not todo:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    T, cols, per = 360, 4, 12
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    paths = []
    for page in range(0, len(todo), per):
        chunk = todo[page:page + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * T, rows * (T + 34)), "white")
        d = ImageDraw.Draw(sheet)
        for i, dev_id in enumerate(chunk):
            with Image.open(folder / f"{dev_id}.jpg") as im:
                im = im.convert("RGB")
                im.thumbnail((T - 8, T - 8))
            x, y = (i % cols) * T, (i // cols) * (T + 34)
            sheet.paste(im, (x + (T - im.width) // 2, y + (T - im.height) // 2))
            label = dev_id if len(dev_id) <= 22 else dev_id[:8] + "…"  # long ids would run into the next photo
            d.text((x + 8, y + T + 4), f"{page + i + 1}. {label}", fill="black", font=font)
        path = out_dir / f"score_sheet_{page // per + 1:02d}.jpg"
        sheet.save(path, quality=85)
        paths.append(path)
    return paths


def clear_own_outputs(cfg: dict[str, Any], sfx: str = "") -> None:
    """Remove earlier own-test results so stale numbers never sit next to a 'nothing to test' message."""
    tables = cfg_path(cfg, "tables_dir")
    gone = [q for q in (tables / f"X1_owntest{sfx}.csv", tables / f"X1_owntest{sfx}_preds.csv",
                        cfg_path(cfg, "figures_dir") / f"X1_owntest{sfx}.png",
                        cfg_path(cfg, "figures_dir") / f"X1_owntest{sfx}_claude.png",
                        tables.parent / f"external_owntest{sfx}.json")
            if q.exists()]
    for q in gone:
        q.unlink()
    if gone:
        print(f"  Removed {len(gone)} earlier own-test output(s).")


LABEL_SOURCES = (("team", "your scores (mean of score_A and score_B)"),
                 ("claude", "Claude's scores (score_claude; an AI rater, not a team label)"))


def evaluate(scores: np.ndarray, prob: np.ndarray, groups: np.ndarray, thr: int, ep: dict[str, Any],
             seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Metric rows and a summary for one set of labels (1-10 scores; good = score >= thr)."""
    y = (scores >= thr).astype(int)
    n_good, n_bad, n = int(y.sum()), int(len(y) - y.sum()), len(y)
    both = n_good > 0 and n_bad > 0
    m = metrics(y, prob) if both else {"bal_acc": np.nan, "auc": np.nan}
    ci = (group_bootstrap(y, prob, groups, int(ep["bootstrap_n"]), seed) if both
          else {"bal_acc": (np.nan, np.nan), "auc": (np.nan, np.nan)})
    rho = float(spearmanr(prob, scores).statistic) if len(np.unique(scores)) > 1 else np.nan
    nan = np.nan
    rows = [
        {"metric": "balanced accuracy", "estimate": m["bal_acc"], "ci_low": ci["bal_acc"][0],
         "ci_high": ci["bal_acc"][1], "n": n, "chance": 0.5},
        {"metric": "ROC AUC", "estimate": m["auc"], "ci_low": ci["auc"][0], "ci_high": ci["auc"][1], "n": n,
         "chance": 0.5},
        {"metric": "accuracy", "estimate": float(np.mean((prob >= 0.5).astype(int) == y)), "ci_low": nan,
         "ci_high": nan, "n": n, "chance": max(n_good, n_bad) / n},
        {"metric": "Spearman(P(good), score)", "estimate": rho, "ci_low": nan, "ci_high": nan, "n": n,
         "chance": 0.0},
    ]
    info = {"n": n, "n_good": n_good, "n_not": n_bad, "n_groups": len(np.unique(groups)), "both": both,
            "m": m, "ci": ci}
    return rows, info


def _agreement(a: np.ndarray, b: np.ndarray, thr: int) -> dict[str, float]:
    """Agreement between two raters' 1-10 scores (see agreement_rows)."""
    from sklearn.metrics import cohen_kappa_score

    ga, gb = (a >= thr).astype(int), (b >= thr).astype(int)
    vary = len(np.unique(a)) > 1 and len(np.unique(b)) > 1
    both = lambda g: len(np.unique(g)) == 2  # noqa: E731
    return {
        "spearman": float(spearmanr(a, b).statistic) if vary else np.nan,
        "same": float((ga == gb).mean()),
        "kappa": float(cohen_kappa_score(ga, gb)) if both(ga) or both(gb) else np.nan,
        "wkappa": float(cohen_kappa_score(a.astype(int), b.astype(int), weights="quadratic",
                                          labels=list(range(1, 11)))) if vary else np.nan,
        "diff": float(np.mean(b - a)),
        "a_ranks_b": float(roc_auc_score(gb, a)) if both(gb) else np.nan,
        "b_ranks_a": float(roc_auc_score(ga, b)) if both(ga) else np.nan,
    }


AGREEMENT_METRICS = (("spearman", "Spearman", 0.0), ("same", "same good / not-good call", np.nan),
                     ("kappa", "Cohen's kappa, good / not-good", 0.0),
                     ("wkappa", "quadratic weighted kappa, 1-10 scores", 0.0),
                     ("diff", "mean difference (second minus first)", 0.0),
                     ("a_ranks_b", "first's score ranks second's good / not-good: ROC AUC", 0.5),
                     ("b_ranks_a", "second's score ranks first's good / not-good: ROC AUC", 0.5))


def agreement_rows(a: pd.Series, b: pd.Series, thr: int, labels: str, what: str,
                   groups: np.ndarray | None = None, n_boot: int = 0, seed: int = 0) -> list[dict[str, Any]]:
    """Agreement between two score columns, on photos that have both.

    Spearman; the share of photos with the same good / not-good call; Cohen's
    kappa on good / not-good (agreement beyond chance); quadratic weighted
    kappa on the 1-10 scores (integer scores; a mean of raters is rounded); the
    mean difference; and how well each rater's 1-10 score ranks the other's
    good / not-good call (ROC AUC: a ceiling to compare a model with). With
    ``groups`` (one per photo, aligned with a and b) and ``n_boot``, 95%
    percentile CIs resample whole groups (cups).
    """
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 2:
        return []
    x, y = d["a"].to_numpy(float), d["b"].to_numpy(float)
    if not (np.all(x == np.round(x)) and np.all(y == np.round(y))):
        x, y = np.round(x), np.round(y)  # weighted kappa needs whole scores
    est = _agreement(x, y, thr)
    ci = {k: (np.nan, np.nan) for k in est}
    if groups is not None and n_boot:
        g = np.asarray(groups)[np.flatnonzero(pd.Series(a).notna().to_numpy() & pd.Series(b).notna().to_numpy())]
        rng = np.random.default_rng(seed)
        ug = np.unique(g)
        members = {k: np.flatnonzero(g == k) for k in ug}
        vals: dict[str, list[float]] = {k: [] for k in est}
        for _ in range(n_boot):
            idx = np.concatenate([members[k] for k in rng.choice(ug, size=len(ug), replace=True)])
            for k, v in _agreement(x[idx], y[idx], thr).items():
                if np.isfinite(v):
                    vals[k].append(v)
        ci = {k: tuple(np.quantile(v, [0.025, 0.975]).tolist()) if len(v) > 10 else (np.nan, np.nan)
              for k, v in vals.items()}
    return [{"labels": labels, "metric": f"{what}: {name}", "estimate": est[k], "ci_low": ci[k][0],
             "ci_high": ci[k][1], "n": len(d), "chance": chance} for k, name, chance in AGREEMENT_METRICS]


def own_test(cfg: dict[str, Any], bundle: dict[str, Any]) -> int:
    """Score the trained classifier on data/own_test against labels/own_test_scores.csv.

    The team's scores (mean of score_A and score_B) are the labels that count.
    An optional score_claude column (an AI rater) is reported separately, never
    mixed into the team's labels.
    """
    ep, seed = ext_params(cfg), int(cfg["seed"])
    crop = bool(bundle.get("crop", False))
    sfx = "_crop" if crop else ""
    folder = cfg_path(cfg, "own_test")
    photos = sorted(folder.glob("own_*.jpg")) if folder.exists() else []
    if not photos:
        print("Own test: no photos in data/own_test yet. Add them with: make owntest SRC=<folder of photos>")
        clear_own_outputs(cfg, sfx)
        return 0
    try:
        s, scores_p = own_scores(cfg, [q.stem for q in photos])
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    sheets = score_sheets(cfg, s, folder)
    if sheets:
        print(f"Own test: {len(sheets)} score sheet(s) in {sheets[0].parent} show each photo that still needs a "
              "score, with its id, in the order of the scores file.")
    s["team"] = s[["score_A", "score_B"]].mean(axis=1)
    s["claude"] = s["score_claude"] if "score_claude" in s.columns else np.nan
    scored = s[s[["team", "claude"]].notna().any(axis=1)].reset_index(drop=True)
    if scored.empty:
        print(f"Own test: {len(s)} photo(s), none scored yet. Fill in score_A (and score_B) in {scores_p}, "
              "then run make test-ext.")
        clear_own_outputs(cfg, sfx)
        return 0
    scored["path"] = [folder / f"{d}.jpg" for d in scored["dev_id"]]
    X_whole, whole_used, _ = embeddings(scored, folder, cfg)
    X, used, how = embeddings(scored, folder, cfg, crop) if crop else (X_whole, whole_used, ["whole"] * len(scored))
    if used != whole_used:
        print(f"ERROR: whole photos and crops were embedded with different models ({whole_used}, {used}); "
              "delete the emb_*.npz caches and run again online.", file=sys.stderr)
        return 1
    rotations = [int(r) for r in embed_params(cfg)["rotations"]]
    if crop and bundle.get("crop_key") != crop_key(cfg):
        print("ERROR: the crop settings (external.crop_min_confidence, geometry, preprocess) changed since the "
              "model was trained. Run make train-ext ARGS=--crop again.", file=sys.stderr)
        return 1
    if used != bundle["embed_model"] or rotations != bundle["rotations"]:
        print(f"ERROR: the model was trained on {bundle['embed_model']} embeddings (rotations {bundle['rotations']}) "
              f"but these are {used} (rotations {rotations}). Run make train-ext again.", file=sys.stderr)
        return 1
    thr = int(bundle["good_threshold"])
    prob = bundle["pipeline"].predict_proba(X)[:, 1]
    # Several shots of one cup are near-duplicates: the CI resamples cups (groups), not shots.
    groups = duplicate_groups(X_whole, float(ep["dup_cosine"]))  # over every scored photo, for the preds file only

    rows: list[dict[str, Any]] = []
    infos: dict[str, dict[str, Any]] = {}
    for src, _ in LABEL_SOURCES:
        mask = scored[src].notna().to_numpy()
        if mask.any():
            # Grouped on this source's photos only, so one rater's extra photos can't change another's CI.
            g = duplicate_groups(X_whole[mask], float(ep["dup_cosine"]))
            r, infos[src] = evaluate(scored[src].to_numpy()[mask], prob[mask], g, thr, ep, seed)
            rows += [{"labels": src, **x} for x in r]
    rows += agreement_rows(scored["score_A"], scored["score_B"], thr, "team", "score_A vs score_B",
                           groups, int(ep["bootstrap_n"]), seed)
    rows += agreement_rows(scored["team"], scored["claude"], thr, "team vs claude", "team mean vs Claude")
    table = pd.DataFrame(rows, columns=["labels", "metric", "estimate", "ci_low", "ci_high", "n", "chance"])
    tables, figs = cfg_path(cfg, "tables_dir"), cfg_path(cfg, "figures_dir")
    _atomic_write_csv(table.round(4), tables / f"X1_owntest{sfx}.csv")
    pred = (prob >= 0.5).astype(int)
    keep = ["dev_id", "score_A", "score_B"] + (["score_claude"] if "score_claude" in scored.columns else [])
    preds = scored[keep].assign(team_score=scored["team"], group=groups, p_good=prob.round(4), pred=pred,
                                good_team=(scored["team"] >= thr).astype("Int64").where(scored["team"].notna()),
                                good_claude=(scored["claude"] >= thr).astype("Int64").where(scored["claude"].notna()))
    preds = preds.assign(input=how)
    _atomic_write_csv(preds, tables / f"X1_owntest{sfx}_preds.csv")
    record = {"created": dt.datetime.now().isoformat(timespec="seconds"), "model_trained": bundle.get("created"),
              "n_photos": len(s), "good_threshold": thr, "embed_model": used,
              "labels": {k: {kk: v[kk] for kk in ("n", "n_good", "n_not", "n_groups")} for k, v in infos.items()},
              "metrics": {f"{r['labels']}: {r['metric']}": {k: r[k] for k in ("estimate", "ci_low", "ci_high", "n",
                                                                             "chance")} for r in rows}}
    record["input"] = "cup crop" if crop else "whole photo"
    record["crops"] = pd.Series(how).value_counts().to_dict()
    out_json = tables.parent / f"external_owntest{sfx}.json"
    out_json.write_text(json.dumps(_json_safe(record), indent=2, allow_nan=False) + "\n")
    for src, name, xlabel in (("team", f"X1_owntest{sfx}.png", "Your score (1-10; mean of raters)"),
                              ("claude", f"X1_owntest{sfx}_claude.png", "Claude's score (1-10; AI rater)")):
        path = figs / name
        mask = scored[src].notna()
        if mask.any():
            figure(pd.DataFrame({"score": scored.loc[mask, src], "good": (scored.loc[mask, src] >= thr).astype(int),
                                 "p_good": prob[mask.to_numpy()]}), path, thr, xlabel)
        elif path.exists():
            path.unlink()

    n_team = int(scored["team"].notna().sum())
    print(f"Own test ({'cup crops' if crop else 'whole photos'}): {len(s)} photo(s); {n_team} scored by the team, "
          f"{len(s) - n_team} not yet.{crop_note(how)}")
    for src, desc in LABEL_SOURCES:
        if src not in infos:
            continue
        inf = infos[src]
        print(f"  Against {desc}: {inf['n']} photo(s), {inf['n_groups']} distinct cup(s); "
              f"{inf['n_good']} good, {inf['n_not']} not.")
        if inf["both"]:
            m, ci = inf["m"], inf["ci"]
            print(f"    balanced accuracy {m['bal_acc']:.3f} (95% CI {ci['bal_acc'][0]:.3f}-{ci['bal_acc'][1]:.3f}), "
                  f"ROC AUC {m['auc']:.3f} (95% CI {ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}); chance 0.5.")
        else:
            print("    balanced accuracy and AUC need both good and not-good photos.")
        if inf["n_groups"] < 20:
            print(f"    NOTE: with {inf['n_groups']} distinct cups the CIs are wide; 20 or more is better.")
    if "team" not in infos:
        print("  The team hasn't scored yet: only Claude's (AI) scores were used. Fill in score_A / score_B.")
    print(f"  Wrote {tables / f'X1_owntest{sfx}.csv'}, X1_owntest{sfx}_preds.csv, the figure(s) and {out_json.name}.")
    return 0


# ---------------------------------------------------------------------------
# Train on the Roboflow set plus the team's scored photos (make train-own)
# ---------------------------------------------------------------------------


def run_combined(cfg: dict[str, Any], quick: bool = False, crop: bool = False, own_only: bool = False,
                 regress: bool = False) -> int:
    """Train on the Roboflow photos plus the team's own scored photos, and test by cross-validation.

    Own photos are labelled by the team only (mean of score_A and score_B; never
    score_claude). Near-identical photos are grouped across both sets so one cup
    never sits on both sides of a split. Metrics are reported for all photos and
    for each source; the own-photo numbers are the ones that say whether the
    model works on our cups. The final model is saved separately
    (models/latte_good.joblib) so make test-ext still tests the Roboflow-only
    model on photos it never saw.
    """
    ep, seed = ext_params(cfg), int(cfg["seed"])
    if quick:
        ep = {**ep, "repeats": 2, "permutations": 20, "perm_repeats": 1, "bootstrap_n": 200}
    thr = int(ep["good_threshold"])
    crop_sfx = "_crop" if crop else ""
    team_rf = not own_only and str(ep["rf_labels"]) == "team"  # the team's scores for the Roboflow photos
    if str(ep["rf_labels"]) not in ("set", "team"):
        print(f"ERROR: external.rf_labels must be 'set' or 'team', not {ep['rf_labels']!r}.", file=sys.stderr)
        return 1
    sfx = crop_sfx + ("_score" if regress else "") + ("_team" if team_rf else "")  # tables and record
    base, rec_name, model_name = (("X3_own", "own_only", "own_good") if own_only
                                  else ("X2_combined", "external_combined", "latte_good"))
    if regress:
        model_name = model_name.replace("_good", "_score")
    if team_rf:
        model_name += "_team"  # the model is <name><crop_sfx>
    rf_folder = cfg_path(cfg, "dev_external") / ep["name"]
    own_folder = cfg_path(cfg, "own_test")
    if own_only:
        rf = pd.DataFrame(columns=["dev_id", "score", "good", "path"])
    else:
        try:
            rf = load_set(rf_folder, thr)
        except FileNotFoundError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        if team_rf:
            try:
                ts, ts_p = team_dev_scores(cfg, rf_folder, rf["dev_id"].tolist())
            except ValueError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 1
            team = ts.set_index("dev_id")[["score_A", "score_B"]].mean(axis=1)
            missing = int(team.reindex(rf["dev_id"]).isna().sum())
            if missing:
                print(f"ERROR: external.rf_labels is 'team' but {missing} of {len(rf)} Roboflow photos have no team "
                      f"score in {ts_p}. Run make devscores and score them, or set external.rf_labels: set.",
                      file=sys.stderr)
                return 1
            rf["score"] = team.reindex(rf["dev_id"]).to_numpy()
            rf["good"] = (rf["score"] >= thr).astype(int)
    photos = sorted(own_folder.glob("own_*.jpg")) if own_folder.exists() else []
    if not photos:
        print("ERROR: no own photos in data/own_test. Add them with make owntest SRC=<folder>.", file=sys.stderr)
        return 1
    try:
        sc, scores_p = own_scores(cfg, [q.stem for q in photos])
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    sc["score"] = sc[["score_A", "score_B"]].mean(axis=1)  # the team's labels only, never score_claude
    own = sc[sc["score"].notna()][["dev_id", "score"]].reset_index(drop=True)
    own_y = (own["score"] >= thr).astype(int)
    need = int(ep["outer_folds"])
    if own_y.sum() < 2 or (len(own_y) - own_y.sum()) < 2:
        print(f"ERROR: {len(own)} own photo(s) have a team score ({int(own_y.sum())} good, "
              f"{int(len(own_y) - own_y.sum())} not). Score them in {scores_p} (score_A, and score_B if you can); "
              "at least 2 good and 2 not-good are needed, and 20 or more photos is much better.", file=sys.stderr)
        return 1
    own["path"] = [own_folder / f"{d}.jpg" for d in own["dev_id"]]

    Xw_own, w_own, _ = embeddings(own, own_folder, cfg)
    X_own, used_own, how_own = embeddings(own, own_folder, cfg, crop) if crop else (Xw_own, w_own,
                                                                                ["whole"] * len(own))
    if own_only:
        Xw_rf, X_rf, used_rf, w_rf, how_rf = (np.empty((0, Xw_own.shape[1])), np.empty((0, X_own.shape[1])),
                                              used_own, w_own, [])
    else:
        Xw_rf, w_rf, _ = embeddings(rf, rf_folder, cfg)
        X_rf, used_rf, how_rf = embeddings(rf, rf_folder, cfg, crop) if crop else (Xw_rf, w_rf, ["whole"] * len(rf))
    if len({used_rf, used_own, w_rf, w_own}) > 1:
        print(f"ERROR: the photos were embedded with different models ({sorted({used_rf, used_own, w_rf, w_own})}); "
              "delete the emb_*.npz caches and run again online.", file=sys.stderr)
        return 1
    df = pd.concat([rf.assign(source="roboflow")[["dev_id", "score", "good", "source"]],
                    own.assign(good=own_y, source="own")[["dev_id", "score", "good", "source"]]],
                   ignore_index=True)
    X = np.vstack([X_rf, X_own])
    how = list(how_rf) + list(how_own)
    y = df["good"].to_numpy().astype(int)
    src = df["source"].to_numpy()
    # Near-duplicates are found on whole photos: crops of different cups look alike.
    groups = duplicate_groups(np.vstack([Xw_rf, Xw_own]), float(ep["dup_cosine"]))
    outer, inner = int(ep["outer_folds"]), int(ep["inner_folds"])
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    if min(per_class) < need:
        print(f"ERROR: only {per_class[1]} good and {per_class[0]} not-good distinct cups; need {need} of each.",
              file=sys.stderr)
        return 1
    n_cups_own = len(np.unique(groups[src == "own"]))
    print(f"{len(df)} photos: {len(rf)} Roboflow + {len(own)} own ({n_cups_own} distinct cups; "
          f"{int(own_y.sum())} good, {int(len(own_y) - own_y.sum())} not by the team's scores); "
          f"input: {'cup crops' if crop else 'whole photos'}.{crop_note(how)}")
    Cs = [float(c) for c in cfg["grids"]["logreg_C"]]
    alphas = [float(a) for a in (cfg.get("grids") or {}).get("score_ridge_alpha", SCORE_ALPHAS)]
    score = df["score"].to_numpy(float)

    def oof_once(labels: np.ndarray, r: int, sc: np.ndarray | None = None) -> tuple[np.ndarray, list[float], Any]:
        """One repeat: (P(good), chosen C or alpha, predicted scores or None). sc = scores for --regress."""
        if regress:
            pr, ps, ch = nested_oof_score(X, score if sc is None else sc, thr, groups, alphas, outer, inner, seed + r)
            return pr, ch, ps
        pr, ch = nested_oof(X, labels, groups, Cs, outer, inner, seed + r)
        return pr, ch, None

    probs, chosen, preds = [], [], []
    for r in range(int(ep["repeats"])):
        prob, c, ps = oof_once(y, r)
        probs.append(prob)
        chosen += c
        preds.append(ps)
    mean_prob = np.mean(probs, axis=0)

    def subset_rows(name: str, mask: np.ndarray) -> list[dict[str, Any]]:
        yy, pp, gg = y[mask], mean_prob[mask], groups[mask]
        if len(np.unique(yy)) < 2:
            return []
        est = metrics(yy, pp)
        ci = group_bootstrap(yy, pp, gg, int(ep["bootstrap_n"]), seed)
        per = pd.DataFrame([metrics(yy, q[mask]) for q in probs])
        return [{"photos": name, "metric": m, "estimate": est[k], "ci_low": ci[k][0], "ci_high": ci[k][1],
                 "per_repeat_mean": per[k].mean(), "per_repeat_sd": per[k].std(ddof=1) if len(per) > 1 else np.nan,
                 "n": int(mask.sum()), "cups": len(np.unique(gg)), "chance": 0.5, "p_value": np.nan}
                for m, k in (("balanced accuracy", "bal_acc"), ("ROC AUC", "auc"))]

    rows = subset_rows("own", src == "own") if own_only else (
        subset_rows("all", np.ones(len(y), bool)) + subset_rows("own", src == "own")
        + subset_rows("roboflow", src == "roboflow"))

    # Permutation test: labels shuffled between whole cups (near-duplicate groups) within each source, keeping
    # each source's class balance; the statistics are the mean balanced accuracy over the first k repeats,
    # overall and on the own photos.
    k = min(int(ep["perm_repeats"]), int(ep["repeats"]))
    obs_all = float(np.mean([metrics(y, q)["bal_acc"] for q in probs[:k]]))
    own_m = src == "own"
    obs_own = float(np.mean([metrics(y[own_m], q[own_m])["bal_acc"] for q in probs[:k]]))
    rng = np.random.default_rng(seed)
    null_all, null_own = [], []
    for i in range(int(ep["permutations"])):
        # --regress shuffles the scores (good follows from them); otherwise the good / not-good labels.
        perm = score.copy() if regress else y.copy()
        for sname in ("roboflow", "own"):
            perm = permute_by_group(perm, groups, rng, mask=src == sname)
        y_perm = (perm >= thr).astype(int) if regress else perm
        oofs = [oof_once(y_perm, r, perm if regress else None)[0] for r in range(k)]
        null_all.append(float(np.mean([metrics(y_perm, q)["bal_acc"] for q in oofs])))
        null_own.append(float(np.mean([metrics(y_perm[own_m], q[own_m])["bal_acc"] for q in oofs])))
        if (i + 1) % 25 == 0:
            print(f"  permutations: {i + 1}/{ep['permutations']}", flush=True)
    tested = (("own", obs_own, np.asarray(null_own)),) if own_only else (
        ("all", obs_all, np.asarray(null_all)), ("own", obs_own, np.asarray(null_own)))
    for name, obs, null in tested:
        p_value = float((1 + np.sum(null >= obs)) / (1 + len(null))) if len(null) else np.nan
        rows.append({"photos": name, "metric": f"permutation test: balanced accuracy, mean of {k} repeats",
                     "estimate": obs, "ci_low": np.nan, "ci_high": np.nan, "per_repeat_mean": np.nan,
                     "per_repeat_sd": np.nan, "n": int((own_m if name == "own" else np.ones(len(y), bool)).sum()),
                     "cups": np.nan, "chance": float(null.mean()) if len(null) else np.nan, "p_value": p_value})
    table = pd.DataFrame(rows)
    tables = cfg_path(cfg, "tables_dir")
    _atomic_write_csv(table.round(4), tables / f"{base}{sfx}.csv")
    oof = df.assign(group=groups, input=how, p_good=mean_prob.round(4), pred=(mean_prob >= 0.5).astype(int))
    if regress:
        oof["score_pred"] = np.mean(preds, axis=0).round(3)
    _atomic_write_csv(oof, tables / f"{base}{sfx}_oof.csv")

    if regress:
        final_model: Any = ScoreModel(alphas, thr, inner, seed).fit(X, score, groups)
        final_param = {"final_alpha": final_model.alpha_, "final_flat": final_model.flat_}
    else:
        final = make_search(Cs, max(2, min(inner, len(np.unique(groups)))), seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final.fit(X, y, groups=groups)
        final_model, final_param = final.best_estimator_, {"final_C": float(final.best_params_["clf__C"])}
    models_dir = cfg_path(cfg, "models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    created = dt.datetime.now().isoformat(timespec="seconds")  # one timestamp for the model and its record
    model_p = models_dir / f"{model_name}{crop_sfx}.joblib"
    joblib.dump({"pipeline": final_model, "embed_model": used_rf,
                 "target": "1-10 score (ridge)" if regress else "good / not-good (logistic)",
                 "rotations": [int(r) for r in embed_params(cfg)["rotations"]], "good_threshold": thr,
                 "input": "cup crop" if crop else "whole photo", "crop": crop,
                 "crop_key": crop_key(cfg) if crop else None,
                 "trained_on": "own (team scores)" if own_only else "roboflow + own (team scores)",
                 # which own photos it saw (file SHA-256), so the field test can rule them out exactly
                 "train_own_sha256": sorted(file_hash(Path(q)) for q in own["path"]),
                 "created": created}, model_p)
    record = {"created": created, "model_sha256": file_sha(model_p), "n_roboflow": len(rf), "n_own": len(own),
              "own_cups": n_cups_own, "n_groups": len(np.unique(groups)), "embed_model": used_rf,
              "good_threshold": thr, "own_labels": "mean of score_A and score_B (team only)",
              "params": {kk: ep[kk] for kk in ("outer_folds", "inner_folds", "repeats", "permutations",
                                               "perm_repeats", "dup_cosine", "bootstrap_n")},
              ("alpha_chosen_counts" if regress else "C_chosen_counts"):
                  pd.Series(chosen).value_counts().sort_index().to_dict(),
              **final_param, "seed": seed, "quick": quick,
              "target": "1-10 score (ridge regression)" if regress else "good / not-good (logistic regression)",
              "roboflow_labels": None if own_only else ("team (mean of score_A and score_B)" if team_rf
                                                        else "the set's own scores (one unknown rater)"),
              "metrics": {f"{r['photos']}: {r['metric']}": {kk: r[kk] for kk in ("estimate", "ci_low", "ci_high",
                                                                                "p_value", "n")} for r in rows}}
    record["input"] = "cup crop" if crop else "whole photo"
    record["crops"] = pd.Series(how).value_counts().to_dict()
    record["trained_on"] = "own only" if own_only else "roboflow + own"
    out_json = tables.parent / f"{rec_name}{sfx}.json"
    out_json.write_text(json.dumps(_json_safe(record), indent=2, allow_nan=False) + "\n")
    o = oof[oof["source"] == "own"]
    figure(o[["score", "good", "p_good"]], cfg_path(cfg, "figures_dir") / f"{base}{sfx}_own.png", thr,
           "Your score (1-10; mean of raters)")

    t = table.set_index(["photos", "metric"])
    for name, label in (("own", "your photos"), ("all", "all photos")):
        if (name, "balanced accuracy") in t.index:
            b, a = t.loc[(name, "balanced accuracy")], t.loc[(name, "ROC AUC")]
            print(f"Cross-validated, {label}: balanced accuracy {b['estimate']:.3f} "
                  f"(95% CI {b['ci_low']:.3f}-{b['ci_high']:.3f}), ROC AUC {a['estimate']:.3f} "
                  f"(95% CI {a['ci_low']:.3f}-{a['ci_high']:.3f}); chance 0.5.")
    for name, label in (("own", "your photos"),) + ((("all", "all photos"),) if not own_only else ()):
        r = t.loc[(name, f"permutation test: balanced accuracy, mean of {k} repeats")]
        print(f"Permutation test, {label}: {r['estimate']:.3f} vs shuffled {r['chance']:.3f}; "
              f"p = {r['p_value']:.3g} (n = {ep['permutations']}).")
    if regress:
        o_all = oof[oof["source"] == "own"]
        rho = spearmanr(o_all["score_pred"], o_all["score"]).statistic
        print(f"Predicted vs actual score, your photos: Spearman {rho:.3f} (out of fold, mean of repeats).")
        if final_model.flat_:
            print("NOTE: in the final fit's inner folds the predicted score didn't track good / not-good, so the "
                  "saved model gives P(good) = 0.5 for every photo.")
    print(f"Wrote {tables / f'{base}{sfx}.csv'}, {base}{sfx}_oof.csv, figures/{base}{sfx}_own.png, "
          f"{out_json.name} and models/{model_name}{crop_sfx}.joblib.")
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


def figure(oof: pd.DataFrame, path: Path, threshold: int, xlabel: str = "Roboflow score (1-10)") -> None:
    """Predicted P(good) against the 1-10 score."""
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
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Predicted P(good)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    plots.save(fig, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--quick", action="store_true", help="2 repeats, 20 permutations (a fast check)")
    ap.add_argument("--crop", action="store_true",
                    help="use a crop of the cup's surface instead of the whole photo (outputs get a _crop suffix)")
    ap.add_argument("--own-only", action="store_true",
                    help="with --with-own: train and test on the team's own photos only (outputs X3_own*)")
    ap.add_argument("--with-own", action="store_true",
                    help="train on the Roboflow photos plus the team's scored own photos (make train-own)")
    ap.add_argument("--regress", action="store_true",
                    help="with --with-own: learn the 1-10 score (ridge) instead of good / not-good "
                         "(outputs get a _score suffix; model own_score*/latte_score*)")
    ap.add_argument("--dev-sheets", action="store_true",
                    help="make devscores: the team's blind score file and sheets for the Roboflow photos")
    ap.add_argument("--test-only", action="store_true",
                    help="don't retrain: score the saved model on the own test photos (make test-ext)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.dev_sheets:
        return dev_sheets(cfg)
    if args.test_only:
        bundle = load_bundle(cfg, args.crop)
        if bundle is None:
            sfx = "_crop" if args.crop else ""
            print(f"ERROR: no trained model (models/external_good{sfx}.joblib). Run make train-ext"
                  f"{' ARGS=--crop' if args.crop else ''} first.", file=sys.stderr)
            return 1
        return own_test(cfg, bundle)
    if args.own_only and not args.with_own:
        print("ERROR: --own-only goes with --with-own (make train-own ARGS=--own-only).", file=sys.stderr)
        return 1
    if args.regress and not args.with_own:
        print("ERROR: --regress goes with --with-own (make train-own ARGS=\"--own-only --crop --regress\").",
              file=sys.stderr)
        return 1
    if args.with_own:
        return run_combined(cfg, args.quick, args.crop, args.own_only, args.regress)
    return run(cfg, args.quick, args.crop)


if __name__ == "__main__":
    sys.exit(main())
