"""The good / not-good latte classifier applied to new photos (the demo and ``make field``).

The model is one of the bundles that ``scripts/train_external.py`` saves
(default ``models/own_good_crop.joblib``: trained on the team's own photos, cup
crops). A new photo goes through exactly the steps used in training:

1. the photo as imported (upright RGB, longest side ``ingest.max_side``, JPEG);
2. for a crop model, the cup's surface as a 512 px masked crop: the automatic
   rim when its edge support is at least ``external.crop_min_confidence``,
   else a central disk of radius 40% of the shorter side (``cup_crop``);
3. the rotation-averaged embedding from the same network the model was trained
   on, never a fallback network;
4. ``pipeline.predict_proba`` (and, for a score model, ``pipeline.predict_score``).

The output is a ranking score, not a calibrated probability: the logistic
regression was trained with balanced class weights on few cups. A score model
(``ScoreModel``, ``make train-own ARGS="--own-only --crop --regress"``) learns
the 1-10 score instead; its P(good) comes from a balanced logistic fit on its
cross-validated predicted scores, so it is a ranking score too.

Which bundle the demo and ``make field`` use is ``external.good_model``.

``seen`` compares the photo with the photos the model was trained on (the
own photos whose SHA-256 the bundle lists, else all of data/own_test): the
whole photo (cosine >= ``external.dup_cosine``) and, for a crop model, the cup
crop it actually sees (cosine >= ``external.crop_dup_cosine``, 0.97), so a
zoomed-in or re-cropped copy of a training cup is caught too. A result on a
training photo is never mistaken for a test on a new cup.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from latte.embed import embed_params, load_embedder, rotation_average
from latte.geometry import Circle, empty_circles, geometry_params, resolve_circle
from latte.io import cfg_path, load_rgb
from latte.preprocess import prepare_cfg, preprocess_params

EXTERNAL_DEFAULTS = {"name": "latte-art-hearts", "good_threshold": 6, "outer_folds": 5, "inner_folds": 3,
                     "repeats": 10, "permutations": 100, "perm_repeats": 3, "dup_cosine": 0.93, "bootstrap_n": 2000,
                     "crop_min_confidence": 0.3, "crop_dup_cosine": 0.97,
                     "field_raters": ["A", "B"], "good_model": "own_good_crop", "rf_labels": "set"}

DEFAULT_GOOD_MODEL = EXTERNAL_DEFAULTS["good_model"]  # used when the config doesn't name one
SCORE_ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]  # grids.score_ridge_alpha when the config has none
# The cross-validation summary that make train-own writes next to each model.
RESULTS_JSON = {"own_good_crop": "own_only_crop.json", "own_good": "own_only.json",
                "own_score_crop": "own_only_crop_score.json", "own_score": "own_only_score.json",
                "latte_score_crop": "external_combined_crop_score.json", "latte_score": "external_combined_score.json",
                "latte_good_crop": "external_combined_crop.json", "latte_good": "external_combined.json",
                "external_good_crop": "external_good_crop.json", "external_good": "external_good.json"}


def ext_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**EXTERNAL_DEFAULTS, **(cfg.get("external") or {})}


def dev_team_scores_path(cfg: dict[str, Any]) -> Path:
    """The team's own scores for the Roboflow photos (paths.dev_team_scores; ids and scores only, committed)."""
    if "dev_team_scores" in (cfg.get("paths") or {}):
        return cfg_path(cfg, "dev_team_scores")
    return cfg_path(cfg, "labels_dir") / "dev_team_scores.csv"


def good_model_name(cfg: dict[str, Any]) -> str:
    """The bundle in models/ that the demo and make field use (external.good_model)."""
    return str(ext_params(cfg)["good_model"])


class ScoreModel:
    """Ridge regression on the 1-10 score; P(good) from a logistic fit on cross-validated predicted scores.

    ``fit(X, score, groups)``:

    1. folds: stratified group k-fold over cups (``inner_folds``, fewer if a
       class has fewer cups), stratified on good = score >= ``threshold``;
    2. alpha: the value in ``alphas`` with the lowest mean squared error of the
       out-of-fold predicted scores (standardise, then ridge);
    3. the regression refitted on everything with that alpha;
    4. P(good): a logistic regression (balanced class weights, like the
       good / not-good classifier) of good on the out-of-fold predicted scores
       of step 2. If its slope is not positive, the inner folds found no usable
       link between predicted score and good, and P(good) is 0.5 for every photo.

    Nothing outside ``X``, ``score`` and ``groups`` is used, so it nests inside
    an outer cross-validation without leakage.
    """

    def __init__(self, alphas: list[float] | None = None, threshold: int = 6, inner_folds: int = 3,
                 seed: int = 42):
        self.alphas = [float(a) for a in (alphas or SCORE_ALPHAS)]
        self.threshold, self.inner_folds, self.seed = int(threshold), int(inner_folds), int(seed)

    @staticmethod
    def _ridge(alpha: float):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=alpha))])

    def fit(self, X: np.ndarray, score: np.ndarray, groups: np.ndarray) -> "ScoreModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold

        X, score, groups = np.asarray(X, float), np.asarray(score, float), np.asarray(groups)
        y = (score >= self.threshold).astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("ScoreModel needs both good and not-good photos")
        n = max(2, min(self.inner_folds, *(len(np.unique(groups[y == c])) for c in (0, 1))))
        splits = list(StratifiedGroupKFold(n, shuffle=True, random_state=self.seed).split(X, y, groups))
        best: tuple[float, float, np.ndarray] | None = None
        for a in self.alphas:
            oof = np.empty(len(score))
            for tr, te in splits:
                oof[te] = self._ridge(a).fit(X[tr], score[tr]).predict(X[te])
            mse = float(np.mean((oof - score) ** 2))
            if best is None or mse < best[0]:
                best = (mse, a, oof)
        assert best is not None
        self.inner_mse_, self.alpha_, self.inner_pred_ = best
        self.reg_ = self._ridge(self.alpha_).fit(X, score)
        cal = LogisticRegression(class_weight="balanced", max_iter=5000).fit(self.inner_pred_[:, None], y)
        self.flat_ = bool(cal.coef_[0, 0] <= 0)
        self.cal_ = cal
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """The predicted 1-10 score (not clipped to 1-10)."""
        return self.reg_.predict(np.asarray(X, float))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.predict_score(X)
        p = np.full(len(s), 0.5) if self.flat_ else self.cal_.predict_proba(s[:, None])[:, 1]
        return np.column_stack([1 - p, p])


def crop_key(cfg: dict[str, Any]) -> str:
    """A short hash of every setting that changes a cup crop, so caches and models never mix crop settings."""
    pp = preprocess_params(cfg)
    settings = {"min_conf": float(ext_params(cfg)["crop_min_confidence"]), "geometry": geometry_params(cfg),
                "size": int(pp["size"]), "shrink": float(pp["radius_shrink"]), "fallback_r": 0.4}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:8]


def cup_circle(rgb: np.ndarray, cfg: dict[str, Any]) -> tuple[Circle, str]:
    """The circle the cup crop uses, and how it was found: "rim" (detected) or "centre" (fallback)."""
    c = resolve_circle("photo", rgb, empty_circles(), geometry_params(cfg)).circle
    if c.r > 0 and np.isfinite(c.confidence) and c.confidence >= float(ext_params(cfg)["crop_min_confidence"]):
        return c, "rim"
    H, W = rgb.shape[:2]
    return Circle(W / 2, H / 2, 0.4 * min(H, W)), "centre"


def cup_crop(rgb: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, str]:
    """The cup's liquid surface as a 512 px masked crop, so the model sees the latte art, not the table.

    Uses the automatic rim detection when its edge support is at least
    external.crop_min_confidence ("rim"; a visual check on both photo sets found
    circles down to about 0.3 still frame the cup well, while near-zero ones
    don't); otherwise a central disk with radius 40% of the shorter side
    ("centre"), which suits close-ups.
    """
    c, how = cup_circle(rgb, cfg)
    return prepare_cfg(rgb, c, cfg).crop, how


def cache_tag(cfg: dict[str, Any], crop: bool) -> str:
    """The name part of an embedding cache file: data/<set>/emb_<tag>.npz."""
    p = embed_params(cfg)
    rotations = [int(r) for r in p["rotations"]]
    tag = (f"{p['model']}{'' if p['pretrained'] else '_random'}_rot{'-'.join(map(str, rotations))}"
           f"{('_crop' + crop_key(cfg)) if crop else ''}")
    return tag.replace("/", "_")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ModelUnavailable(RuntimeError):
    """The saved model can't be used as trained (missing, other settings, or its network won't load)."""


@dataclass
class Seen:
    """How close a photo is to the nearest training photo (whole photo, and cup crop for a crop model)."""
    whole: float
    whole_id: str
    crop: float | None = None
    crop_id: str = ""

    def is_training(self, cfg: dict[str, Any]) -> bool:
        ep = ext_params(cfg)
        return bool(self.whole >= float(ep["dup_cosine"])
                    or (self.crop is not None and self.crop >= float(ep["crop_dup_cosine"])))

    @property
    def nearest_id(self) -> str:
        if self.crop is not None and self.crop > self.whole:
            return self.crop_id
        return self.whole_id


@dataclass
class GoodResult:
    p_good: float  # the model's score in [0, 1]; good if >= 0.5 (a ranking score, not a calibrated probability)
    good: bool
    how: str  # "rim", "centre" or "whole"
    circle: Circle | None  # the circle the crop used (None for a whole-photo model)
    crop: np.ndarray  # what the model saw
    score_pred: float | None = None  # a score model's predicted score: shrunk toward the mean, a ranking only
    seen: Seen | None = None  # None: not checked (the model wasn't trained on own photos)
    seen_error: str = ""  # why the check couldn't run


def _unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-12)


class GoodScorer:
    """A saved good / not-good bundle plus the network it needs, checked against the current settings."""

    def __init__(self, cfg: dict[str, Any], name: str | None = None):
        import joblib

        name = name or good_model_name(cfg)
        self.cfg, self.name = cfg, name
        self.path = cfg_path(cfg, "models_dir") / f"{name}.joblib"
        if not self.path.exists():
            how = "--own-only --crop --regress" if "score" in name else "--own-only --crop"
            raise ModelUnavailable(f"{self.path} not found. Train it with: make train-own ARGS=\"{how}\"")
        self.bundle: dict[str, Any] = joblib.load(self.path)
        self.sha = file_sha(self.path)
        b = self.bundle
        self.crop = bool(b.get("crop", False))
        self.threshold = int(b["good_threshold"])
        rotations = [int(r) for r in embed_params(cfg)["rotations"]]
        if [int(r) for r in b["rotations"]] != rotations:
            raise ModelUnavailable(f"{self.path.name} was trained with rotations {b['rotations']}, "
                                   f"but embed.rotations is now {rotations}.")
        if self.crop and b.get("crop_key") != crop_key(cfg):
            raise ModelUnavailable(f"The crop settings changed since {self.path.name} was trained "
                                   "(external.crop_min_confidence, geometry or preprocess). Retrain it.")
        self.rotations = rotations
        self._emb = None
        self._ref: dict[str, Any] | None = None

    # -- the network -------------------------------------------------------
    def warm(self) -> None:
        """Load the network now, so a missing download fails at startup rather than on the first photo."""
        if self._emb is None:
            import torch

            model = self.bundle["embed_model"]
            p = embed_params(self.cfg)
            if int(p.get("threads") or 0) > 0:
                torch.set_num_threads(int(p["threads"]))
            torch.manual_seed(int(self.cfg.get("seed", 42)))  # same weights as training for a random-weights model
            try:
                emb = load_embedder({**p, "model": model, "fallback": ""})
            except Exception as err:  # no weights offline, unknown model, ...
                raise ModelUnavailable(f"{model} can't be loaded ({type(err).__name__}: {err}). "
                                       "Run make weights while online.") from err
            if getattr(emb, "fell_back", False) or emb.name != model:
                raise ModelUnavailable(f"{model} can't be loaded (got {emb.name}). Run make weights while online.")
            self._emb = emb

    def embed(self, img: np.ndarray) -> np.ndarray:
        self.warm()
        return rotation_average(self._emb, img, self.rotations).astype(np.float32).astype(np.float64)

    def model_input(self, rgb: np.ndarray) -> tuple[np.ndarray, str, Circle | None]:
        """(what the model sees, how it was cropped, the circle used)."""
        if not self.crop:
            return rgb, "whole", None
        circle, how = cup_circle(rgb, self.cfg)
        return prepare_cfg(rgb, circle, self.cfg).crop, how, circle

    # -- what the model was trained on ------------------------------------
    @property
    def trained_on_own(self) -> bool:
        return "own" in str(self.bundle.get("trained_on", ""))

    def reference(self) -> dict[str, Any]:
        """The training photos' ids and embeddings (whole, and crop for a crop model).

        The training photos are the own photos whose SHA-256 the bundle lists
        (older bundles: every photo in data/own_test). Embeddings come from the
        caches train_external wrote, and any photo missing from them is embedded
        now with this model's network, so the check is always complete. Raises
        ModelUnavailable if a training photo is no longer in data/own_test.
        """
        if self._ref is None:
            folder = cfg_path(self.cfg, "own_test")
            files = {file_sha(f): f for f in sorted(folder.glob("own_*.jpg"))} if folder.exists() else {}
            want = self.bundle.get("train_own_sha256")
            if want is not None:
                missing = sorted(set(want) - set(files))
                if missing:
                    raise ModelUnavailable(f"{len(missing)} of the {len(want)} photos {self.path.name} was trained on "
                                           "are no longer in data/own_test, so new photos can't be checked against "
                                           "them. Restore data/own_test (git checkout data/own_test).")
                files = {h: files[h] for h in sorted(want)}
            elif not files:
                raise ModelUnavailable("data/own_test is empty, so new photos can't be checked against the "
                                       "training photos.")
            hashes = list(files)
            ref: dict[str, Any] = {"ids": [files[h].stem for h in hashes]}
            for kind in ("whole", "crop") if self.crop else ("whole",):
                cache_p = folder / f"emb_{cache_tag(self.cfg, crop=kind == 'crop')}.npz"
                cached: dict[str, np.ndarray] = {}
                if cache_p.exists():
                    with np.load(cache_p, allow_pickle=False) as z:
                        if str(z["model"]) == self.bundle["embed_model"]:
                            cached = dict(zip(z["hashes"].tolist(), z["emb"]))
                rows = []
                for h in hashes:
                    if h in cached:
                        rows.append(np.asarray(cached[h], np.float64))
                    else:  # not cached (a fresh clone): embed it now, exactly as training did
                        rgb = load_rgb(files[h])
                        rows.append(self.embed(self.model_input(rgb)[0] if kind == "crop" else rgb))
                ref[kind] = _unit(np.vstack(rows))
            self._ref = ref
        return self._ref

    def seen(self, whole_emb: np.ndarray, crop_emb: np.ndarray | None = None) -> Seen:
        ref = self.reference()
        sims = ref["whole"] @ _unit(whole_emb)
        i = int(np.argmax(sims))
        out = Seen(float(sims[i]), ref["ids"][i])
        if self.crop and crop_emb is not None:
            sc = ref["crop"] @ _unit(crop_emb)
            j = int(np.argmax(sc))
            out.crop, out.crop_id = float(sc[j]), ref["ids"][j]
        return out

    # -- one photo ---------------------------------------------------------
    def score(self, rgb: np.ndarray, check_seen: bool = True) -> GoodResult:
        """Score one photo that has been processed like an import (see latte.inference.as_ingested)."""
        img, how, circle = self.model_input(rgb)
        x = self.embed(img)
        pipe = self.bundle["pipeline"]
        p = float(pipe.predict_proba(x[None])[0, 1])
        s = float(pipe.predict_score(x[None])[0]) if hasattr(pipe, "predict_score") else None
        res = GoodResult(p, p >= 0.5, how, circle, img, score_pred=s)
        if check_seen and self.trained_on_own:
            try:
                whole = self.embed(rgb) if self.crop else x
                res.seen = self.seen(whole, x if self.crop else None)
            except ModelUnavailable as err:
                res.seen_error = str(err)
        return res

    # -- how good it was in cross-validation ------------------------------
    def cv_summary(self) -> dict[str, Any] | None:
        """The cross-validated numbers make train-own wrote for this model, if they belong to this exact fit."""
        name = RESULTS_JSON.get(self.name)
        path = cfg_path(self.cfg, "tables_dir").parent / name if name else None
        if path is None or not path.exists():
            return None
        rec = json.loads(path.read_text())
        if "model_sha256" in rec:
            if rec["model_sha256"] != self.sha:
                return None  # numbers from another fit: don't show them next to this model
        elif rec.get("created") != self.bundle.get("created"):  # older records: no model hash
            return None
        m = rec.get("metrics") or {}
        auc = m.get("own: ROC AUC") or m.get("ROC AUC") or {}
        bal = m.get("own: balanced accuracy") or m.get("balanced accuracy") or {}
        perm = next((v for k, v in m.items() if "permutation" in k and k.startswith("own")), None) \
            or next((v for k, v in m.items() if "permutation" in k), None) or {}
        return {"auc": auc.get("estimate"), "auc_ci": (auc.get("ci_low"), auc.get("ci_high")),
                "bal_acc": bal.get("estimate"), "p_value": perm.get("p_value"),
                "photos": rec.get("n_own") or rec.get("n"), "cups": rec.get("own_cups") or rec.get("n_groups")}
