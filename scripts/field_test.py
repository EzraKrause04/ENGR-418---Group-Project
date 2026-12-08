"""Field test: the frozen good / not-good model on new cups it has never seen.

    make field SRC=<folder of new photos>   # import, predict (hidden), blind score sheets
    # each rater in external.field_raters scores every photo 1-10 in labels/field_test_scores.csv
    # (score_A, score_B), without opening results/field/predictions.csv
    make field                               # results, once every photo has every rater's score

Protocol (so the result is an honest real-world test):

1. **One frozen model.** The model is ``models/<--model>.joblib`` (default
   ``external.good_model``: own_score_crop, the score model on cup crops).
   Its SHA-256 is written next to every prediction. If the model file changes after the first prediction, the run
   stops: a field test uses one model from start to finish.
2. **Predictions before labels.** New photos are predicted as soon as they are
   imported, and appended to results/field/predictions.csv. Existing rows are
   never changed, and ``--restart`` (predict everything again) is refused once
   any score exists. Committing that file before scoring makes the order
   provable in git history.
3. **Blind scoring.** Nothing about the predictions is printed until every
   photo has a score from every rater in ``external.field_raters`` (decide this
   before scoring; default A and B). When results are first shown, a hash of
   the scores is logged; if the scores change afterwards, the run stops unless
   ``--labels-changed`` is given, and that is recorded in the results.
4. **New cups only.** Photos from data/own_test (the original or the stored
   copy) are not imported. A photo whose whole photo (cosine >=
   ``external.dup_cosine``) or cup crop (cosine >= ``external.crop_dup_cosine``)
   is near-identical to a training photo is flagged ``in_training`` and left out
   of the metrics. The check runs against every training photo or the run stops.
5. **Labels.** The team's 1-10 scores (mean of the required raters; good = at
   least the model's threshold, 6). Never score_claude.
6. **Metrics.** ROC AUC and balanced accuracy (cut-off 0.5) with 95% CIs that
   resample whole cups (photos linked by a near-identical whole photo or crop),
   a one-sided permutation p for AUC (labels shuffled between whole cups,
   predictions fixed), and Spearman between the score and P(good). Every
   predicted photo must still be there and scored: none can drop out silently.

Every prediction, restart and evaluation is appended to results/field/log.json.

Outputs: data/field_test/ (photos, MANIFEST.csv, PROVENANCE.txt),
labels/field_test_scores.csv, results/field/predictions.csv and log.json,
results/qa/field/score_sheet_NN.jpg, and after scoring
results/tables/X4_field.csv, X4_field_preds.csv, results/figures/X4_field.png
and results/field_test.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_dev as imp  # noqa: E402
import train_external as te  # noqa: E402

from latte.goodmodel import GoodScorer, ModelUnavailable, ext_params  # noqa: E402
from latte.io import DEFAULT_CONFIG, _atomic_write_csv, cfg_path, load_config  # noqa: E402

PRED_COLS = ["dev_id", "p_good", "pred", "input", "seen_cosine", "seen_crop_cosine", "seen_id", "in_training",
             "model", "model_sha256", "predicted_at"]
PERMUTATIONS = 2000


class FieldError(RuntimeError):
    """The field-test protocol would be broken: stop and say why."""


def paths(cfg: dict[str, Any]) -> dict[str, Path]:
    root = Path(cfg["_root"])
    p = cfg.get("paths") or {}
    field_dir = root / p.get("field_dir", "results/field")
    return {"photos": root / p.get("field_test", "data/field_test"),
            "scores": root / p.get("field_test_scores", "labels/field_test_scores.csv"),
            "preds": field_dir / "predictions.csv", "log": field_dir / "log.json"}


def raters(cfg: dict[str, Any]) -> list[str]:
    r = [str(x).strip().upper() for x in (ext_params(cfg).get("field_raters") or [])]
    if not r or any(x not in ("A", "B") for x in r):
        raise FieldError("external.field_raters must list A and/or B (the score_A / score_B columns).")
    return r


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def read_log(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text()) if path.exists() else []


def append_log(path: Path, event: dict[str, Any]) -> None:
    log = read_log(path)
    log.append({"at": now(), **event})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(te._json_safe(log), indent=2, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def overlaps(src: Path, root: Path) -> bool:
    """src is root, inside it, or contains it."""
    return src == root or root in src.parents or src in root.parents


def stored_ids(folder: Path) -> set[str]:
    """Ids of a folder's photos, plus the pixel id of each stored copy (a re-import of the copy is the same cup)."""
    out: set[str] = set()
    for f in folder.glob("own_*.jpg"):
        out.add(f.stem)
        out.add(imp.pixel_id(f.read_bytes()))
    return out


def import_photos(cfg: dict[str, Any], src: Path, out: Path) -> int:
    """Add the photos in src to data/field_test; photos from data/own_test are skipped."""
    src = src.expanduser().resolve()
    for root, what in ((cfg_path(cfg, "dev_external").resolve(), "the external (Roboflow) set"),
                       (cfg_path(cfg, "own_test").resolve(), "the training photos (data/own_test)"),
                       (out.resolve(), "the field-test folder itself")):
        if overlaps(src, root):
            print(f"ERROR: {src} is or contains {what}; the field test needs a folder of new photos only.",
                  file=sys.stderr)
            return 1
    if src.is_dir():
        heic = [f.name for f in src.rglob("*") if f.suffix.lower() in (".heic", ".heif")]
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            heic = [n for n in z.namelist() if n.lower().endswith((".heic", ".heif"))]
    else:
        heic = []
    if heic:
        print(f"WARNING: {len(heic)} HEIC photo(s) can't be read and are skipped. Set the iPhone to "
              "Settings > Camera > Formats > Most Compatible, or export them as JPEG.")
    exts = {e.lower() for e in cfg["ingest"]["extensions"]}
    max_side, quality = int(cfg["ingest"]["max_side"]), int(cfg["ingest"]["jpeg_quality"])
    training = stored_ids(cfg_path(cfg, "own_test"))
    try:
        with imp.open_source(src, exts) as items:
            roboflow = [m.path for m in items if imp.ROBOFLOW_NAME.match(PurePosixPath(m.path).stem)]
            if roboflow:
                print(f"ERROR: {len(roboflow)} file(s) look like a Roboflow export ({roboflow[0]}); "
                      "the field test is for photos the team took.", file=sys.stderr)
                return 1
            out.mkdir(parents=True, exist_ok=True)
            rows = imp.import_own(items, out, max_side, quality)
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        print(f"ERROR: can't read {src.name}: {e}", file=sys.stderr)
        return 1
    for r in rows:
        if r["status"] == "kept":
            dst = out / f"{r['dev_id']}.jpg"
            if r["dev_id"] in training or imp.pixel_id(dst.read_bytes()) in training:
                dst.unlink(missing_ok=True)
                r["status"] = "in_training_set"
    counts = pd.Series([r["status"] for r in rows], dtype=str).value_counts().to_dict()
    ids = sorted(f.stem for f in out.glob("own_*.jpg"))
    _atomic_write_csv(pd.DataFrame({"dev_id": ids}), out / "MANIFEST.csv")
    dropped = "\n".join(f"  {k.replace('_', ' ')}: {v}" for k, v in sorted(counts.items()) if k != "kept")
    (out / "PROVENANCE.txt").write_text(
        f"""Field-test photos (new cups, taken by the team)
Last import: {dt.date.today().isoformat()}
Photos:      {len(ids)}
Last import, not added:
{dropped or "  none"}

New cups for testing the frozen good / not-good model (make field). Never used for training.
Metadata (EXIF incl. GPS, XMP, ICC) was stripped and images resized like make ingest.
Photos are named own_<hash of their pixels>, so no file names, folders or capture times are kept.
Scores go in labels/field_test_scores.csv; the model's predictions in results/field/predictions.csv.
""")
    print(f"Added {counts.get('kept', 0)} photo(s) to {out}; it now holds {len(ids)}.")
    for status in ("already_imported", "in_training_set", "dropped_duplicate", "dropped_unreadable",
                   "dropped_metadata"):
        if counts.get(status):
            print(f"  {status.replace('_', ' ')}: {counts[status]}"
                  + ("  (from data/own_test, so not a new cup)" if status == "in_training_set" else ""))
    return 0


# ---------------------------------------------------------------------------
# Predict (append-only, before any score is seen)
# ---------------------------------------------------------------------------


def read_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=PRED_COLS)
    p = pd.read_csv(path, dtype={"dev_id": str, "seen_id": str, "model_sha256": str, "input": str})
    missing = [c for c in PRED_COLS if c not in p.columns]
    if missing:
        raise FieldError(f"{path} is missing the column(s) {', '.join(missing)}; it wasn't written by this version. "
                         "Start over with make field ARGS=--restart (only possible before any score exists).")
    return p


def embed_set(cfg: dict[str, Any], scorer: GoodScorer, folder: Path,
              ids: list[str]) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """Whole-photo and (crop model) crop embeddings of field photos, cached in the field folder."""
    scorer.warm()  # the model's own network loads, or we stop: never the fallback, never a rewritten cache
    df = pd.DataFrame({"dev_id": ids, "path": [folder / f"{i}.jpg" for i in ids]})
    Xw, used_w, _ = te.embeddings(df, folder, cfg)
    Xc, used_c, how = te.embeddings(df, folder, cfg, crop=True) if scorer.crop else (None, used_w, ["whole"] * len(ids))
    model = scorer.bundle["embed_model"]
    if used_w != model or used_c != model:
        raise ModelUnavailable(f"The model needs {model} embeddings, but {used_w} was used. Run make weights "
                               f"while online, delete {folder}/emb_*.npz, and run make field again.")
    return Xw, Xc, how


def predict_new(cfg: dict[str, Any], scorer: GoodScorer, P: dict[str, Path]) -> tuple[pd.DataFrame, int]:
    """Predict every photo that has no prediction yet; existing predictions are never changed."""
    preds = read_predictions(P["preds"])
    if len(preds) and set(preds["model_sha256"]) != {scorer.sha}:
        raise FieldError(
            f"{scorer.path.name} has changed since the first field-test predictions "
            f"(was {sorted(set(preds['model_sha256']))[0][:12]}, now {scorer.sha[:12]}). A field test must use one "
            "frozen model: restore that model file.")
    folder = P["photos"]
    photos = sorted(folder.glob("own_*.jpg")) if folder.exists() else []
    todo = [q.stem for q in photos if q.stem not in set(preds["dev_id"])]
    if not todo:
        return preds, 0
    if scorer.trained_on_own:
        scorer.reference()  # every training photo is available to check against, or ModelUnavailable
    Xw, Xc, how = embed_set(cfg, scorer, folder, todo)
    prob = scorer.bundle["pipeline"].predict_proba(Xc if scorer.crop else Xw)[:, 1]
    seen = [scorer.seen(Xw[i], Xc[i] if Xc is not None else None) if scorer.trained_on_own else None
            for i in range(len(todo))]
    new = pd.DataFrame({
        "dev_id": todo, "p_good": prob.round(4), "pred": (prob >= 0.5).astype(int), "input": how,
        "seen_cosine": [round(s.whole, 4) if s else np.nan for s in seen],
        "seen_crop_cosine": [round(s.crop, 4) if s and s.crop is not None else np.nan for s in seen],
        "seen_id": [s.nearest_id if s else "" for s in seen],
        "in_training": [int(s.is_training(cfg)) if s else 0 for s in seen],
        "model": scorer.name, "model_sha256": scorer.sha, "predicted_at": now()})
    out = pd.concat([preds, new], ignore_index=True)[PRED_COLS] if len(preds) else new[PRED_COLS]
    _atomic_write_csv(out, P["preds"])
    append_log(P["log"], {"event": "predicted", "n_new": len(new), "ids": todo, "model": scorer.name,
                          "model_sha256": scorer.sha, "n_in_training": int(new["in_training"].sum())})
    return out, len(new)


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------


def field_groups(Xw: np.ndarray, Xc: np.ndarray | None, cfg: dict[str, Any]) -> np.ndarray:
    """One group per cup: photos linked by a near-identical whole photo or (crop model) cup crop."""
    ep = ext_params(cfg)
    U = Xw / np.linalg.norm(Xw, axis=1, keepdims=True).clip(1e-12)
    adj = (U @ U.T) >= float(ep["dup_cosine"])
    if Xc is not None:
        V = Xc / np.linalg.norm(Xc, axis=1, keepdims=True).clip(1e-12)
        adj |= (V @ V.T) >= float(ep["crop_dup_cosine"])
    return connected_components(adj, directed=False)[1]


def scores_hash(s: pd.DataFrame, cols: list[str]) -> str:
    d = s[["dev_id"] + cols].sort_values("dev_id").astype(str)
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()


def auc_permutation(y: np.ndarray, prob: np.ndarray, groups: np.ndarray, n: int, seed: int) -> float:
    """One-sided p for AUC > chance: labels shuffled between whole cups, predictions fixed."""
    from sklearn.metrics import roc_auc_score

    obs = roc_auc_score(y, prob)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n):
        yp = te.permute_by_group(y, groups, rng)
        if len(np.unique(yp)) == 2:
            null.append(roc_auc_score(yp, prob))
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def evaluate(cfg: dict[str, Any], scorer: GoodScorer, P: dict[str, Path], preds: pd.DataFrame, s: pd.DataFrame,
             cols: list[str], labels_changed: bool) -> int:
    ep, seed, thr = ext_params(cfg), int(cfg["seed"]), scorer.threshold
    h = scores_hash(s, cols)
    shown = [e for e in read_log(P["log"]) if e.get("event") == "evaluated"]
    changed = bool(shown) and (shown[-1].get("scores_sha256") != h or shown[-1].get("raters") != cols)
    if changed and not labels_changed:
        raise FieldError("The scores (or external.field_raters) changed after the results were first shown. "
                         "Labels set after seeing results aren't blind. If the change is a genuine correction, run "
                         "make field ARGS=--labels-changed; the results will then say so.")
    d = preds.merge(s[["dev_id"] + cols], on="dev_id", how="left")
    d["team"] = d[cols].mean(axis=1)
    d["in_training"] = d["in_training"].astype(int)
    if scorer.trained_on_own and d["seen_cosine"].isna().any():
        raise FieldError("Some predictions were never checked against the training photos. "
                         "Start over with make field ARGS=--restart (only possible before any score exists).")
    test = d[d["in_training"] == 0].reset_index(drop=True)
    left_out = d[d["in_training"] == 1]["dev_id"].tolist()
    if test.empty:
        print("Field test: every photo is a near-copy of a training photo, so there is nothing to test.")
        return 0
    Xw, Xc, _ = embed_set(cfg, scorer, P["photos"], test["dev_id"].tolist())
    groups = field_groups(Xw, Xc, cfg)
    y = (test["team"] >= thr).astype(int).to_numpy()
    prob = test["p_good"].astype(float).to_numpy()
    rows, info = te.evaluate(test["team"].to_numpy(), prob, groups, thr, ep, seed)
    p_auc = auc_permutation(y, prob, groups, PERMUTATIONS, seed) if info["both"] else np.nan
    for r in rows:
        r["p_value"] = p_auc if r["metric"] == "ROC AUC" else np.nan
    if len(cols) == 2:
        rows += [{**r, "p_value": np.nan} for r in te.agreement_rows(test["score_A"], test["score_B"], thr, "team",
                                                                     "score_A vs score_B")]
    table = pd.DataFrame(rows)[["metric", "estimate", "ci_low", "ci_high", "n", "chance", "p_value"]]
    table.insert(4, "cups", info["n_groups"])
    tables, figs = cfg_path(cfg, "tables_dir"), cfg_path(cfg, "figures_dir")
    _atomic_write_csv(table.round(4), tables / "X4_field.csv")
    keep = ["dev_id"] + cols + ["team", "p_good", "pred", "input", "seen_cosine", "seen_crop_cosine"]
    _atomic_write_csv(test[keep].assign(good=y, group=groups), tables / "X4_field_preds.csv")
    te.figure(pd.DataFrame({"score": test["team"], "good": y, "p_good": prob}), figs / "X4_field.png", thr,
              "Your score (1-10; mean of raters)")
    append_log(P["log"], {"event": "evaluated", "scores_sha256": h, "raters": cols, "n": len(test),
                          "labels_changed_after_results": changed})
    n_changes = sum(bool(e.get("labels_changed_after_results")) for e in read_log(P["log"]))
    cv = scorer.cv_summary()
    record = {"created": now(), "model": scorer.name, "model_sha256": scorer.sha,
              "model_trained": scorer.bundle.get("created"), "first_prediction": str(preds["predicted_at"].min()),
              "good_threshold": thr, "labels": f"mean of {', '.join('score_' + c for c in cols)} (team only)",
              "n_predicted": len(d), "n_photos": len(test), "n_cups": info["n_groups"], "n_good": info["n_good"],
              "n_not": info["n_not"], "left_out_in_training": left_out, "permutations": PERMUTATIONS,
              "scores_sha256": h, "label_changes_after_results": n_changes,
              "restarts": sum(e.get("event") == "restart" for e in read_log(P["log"])),
              "metrics": {r["metric"]: {k: r[k] for k in ("estimate", "ci_low", "ci_high", "n", "chance", "p_value")}
                          for r in rows},
              "cross_validated_before": cv}
    out_json = tables.parent / "field_test.json"
    out_json.write_text(json.dumps(te._json_safe(record), indent=2, allow_nan=False) + "\n")

    print(f"Field test ({scorer.name}, frozen at {scorer.sha[:12]}): {len(test)} new photo(s) of "
          f"{info['n_groups']} distinct cup(s); {info['n_good']} good, {info['n_not']} not by your scores."
          + (f" {len(left_out)} near-copies of training photos left out." if left_out else ""))
    if info["both"]:
        m, ci = info["m"], info["ci"]
        print(f"  ROC AUC {m['auc']:.3f} (95% CI {ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}), permutation p = {p_auc:.4f} "
              f"(one-sided, {PERMUTATIONS} cup-level shuffles); chance 0.5.")
        print(f"  Balanced accuracy {m['bal_acc']:.3f} (95% CI {ci['bal_acc'][0]:.3f}-{ci['bal_acc'][1]:.3f}) "
              "at the fixed cut-off 0.5.")
    else:
        print("  AUC and balanced accuracy need both good and not-good cups: pour some of each.")
    if len(np.unique(test["team"])) > 1:
        print(f"  Spearman between P(good) and your score: {float(spearmanr(prob, test['team']).statistic):.3f}.")
    if cv and cv.get("auc") is not None:
        lo, hi = cv["auc_ci"]
        print(f"  For comparison, cross-validated on the training photos: AUC {cv['auc']:.3f} "
              f"(95% CI {lo:.3f}-{hi:.3f}), {cv['cups']} cups.")
    if info["n_groups"] < 20:
        print(f"  NOTE: with {info['n_groups']} distinct cups the CIs are wide; 20 or more is better.")
    if n_changes:
        print(f"  NOTE: the scores were changed {n_changes} time(s) after results were shown; this is recorded.")
    print(f"  Wrote {tables / 'X4_field.csv'}, X4_field_preds.csv, figures/X4_field.png and {out_json.name}.")
    return 0


# ---------------------------------------------------------------------------


def run(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    P = paths(cfg)
    cols = raters(cfg)
    scorer = GoodScorer(cfg, args.model)
    if args.add is not None:
        if not args.add.expanduser().exists():
            print(f"ERROR: {args.add} not found.", file=sys.stderr)
            return 1
        rc = import_photos(cfg, args.add, P["photos"])
        if rc:
            return rc
    photos = sorted(P["photos"].glob("own_*.jpg")) if P["photos"].exists() else []
    if args.restart and P["preds"].exists():
        s0, _ = te.own_scores(cfg, [q.stem for q in photos], P["scores"], "data/field_test")
        filled = int(s0[["score_A", "score_B"]].notna().any(axis=1).sum())
        if filled:
            raise FieldError(f"{filled} photo(s) already have scores, so the predictions can't be redone: they "
                             "must come before the labels. Keep the current predictions.")
        old = read_predictions(P["preds"])
        P["preds"].unlink()
        append_log(P["log"], {"event": "restart", "n_deleted": len(old),
                              "old_model_sha256": sorted(set(old["model_sha256"]))})
        print(f"Deleted {len(old)} prediction(s); every field photo is predicted again.")
    if not photos:
        print("Field test: no photos yet. Add new cups with: make field SRC=<folder of photos>")
        return 0
    preds, n_new = predict_new(cfg, scorer, P)
    if n_new:
        print(f"Predicted {n_new} new photo(s) with the frozen model ({scorer.name}, {scorer.sha[:12]}). "
              f"The predictions are in {P['preds']}: don't open it until every score is in.")
    gone = sorted(set(preds["dev_id"]) - {q.stem for q in photos})
    if gone:
        raise FieldError(f"{len(gone)} predicted photo(s) are no longer in {P['photos']} ({', '.join(gone[:3])}). "
                         "Every predicted cup must stay in the test: restore them (git checkout data/field_test).")
    s, _ = te.own_scores(cfg, [q.stem for q in photos], P["scores"], "data/field_test")
    sheets = te.score_sheets(cfg, s, P["photos"], sub="field")
    need = s[s[["score_" + c for c in cols]].isna().any(axis=1)]
    if len(need):
        who = " and ".join("score_" + c for c in cols)
        print(f"Field test: {len(photos)} photo(s); {len(need)} still need {who}. Score each from 1 to 10 in "
              f"{P['scores']}, each rater blind to the other, using the sheets in "
              f"{cfg_path(cfg, 'qa_dir') / 'field'}{' (' + str(len(sheets)) + ' sheet(s))' if sheets else ''}. "
              "Results appear once every photo has every score, so scoring stays blind.")
        if n_new:
            print("Tip: commit data/field_test and results/field/ now, before scoring, so the history shows the "
                  "predictions came first.")
        return 0
    return evaluate(cfg, scorer, P, preds, s, ["score_" + c for c in cols], args.labels_changed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--add", type=Path, metavar="SRC", help="a folder or .zip of new photos to add first")
    ap.add_argument("--model", default=None,
                    help="models/<name>.joblib (default: external.good_model in the config)")
    ap.add_argument("--restart", action="store_true",
                    help="delete the predictions and predict again (only before any score exists)")
    ap.add_argument("--labels-changed", action="store_true",
                    help="accept scores that changed after the results were shown (recorded in the results)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    try:
        return run(args, cfg)
    except (ModelUnavailable, FieldError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
