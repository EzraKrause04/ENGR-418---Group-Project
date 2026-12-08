"""make field (frozen-model field test on new cups) and the good / not-good card in the demo."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import run_script, write_photo
from synth import cup_photo
from test_train_external import own_photos, small_config

from latte.goodmodel import GoodResult, GoodScorer, ModelUnavailable, Seen, cup_crop
from latte.io import REPO_ROOT, cfg_path, load_config, load_rgb


def _demo():
    spec = importlib.util.spec_from_file_location("demo", REPO_ROOT / "app" / "demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def trained(project, cfg, tmp_path):
    """12 scored own photos and an own-only crop model trained on them (random-weights network)."""
    small_config(project)
    p = project / "configs" / "default.yaml"
    c = yaml.safe_load(p.read_text())
    c["external"]["outer_folds"] = 2
    c["external"]["crop_dup_cosine"] = 1.01  # random-weight crops all look alike
    p.write_text(yaml.safe_dump(c))
    src = own_photos(tmp_path, 12)
    assert run_script("scripts/import_dev.py", project, "--own", str(src)).returncode == 0
    ids = sorted(q.stem for q in cfg_path(cfg, "own_test").glob("own_*.jpg"))
    cfg_path(cfg, "own_test_scores").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"dev_id": ids, "score_A": ["8", "3"] * 6, "score_B": ""}).to_csv(cfg_path(cfg, "own_test_scores"),
                                                                                  index=False)
    r = run_script("scripts/train_external.py", project, "--with-own", "--own-only", "--crop", "--regress")
    assert r.returncode == 0, r.stderr + r.stdout
    return load_config(p), src


def new_cups(tmp_path: Path, n: int = 6) -> Path:
    src = tmp_path / "new"
    for i in range(n):
        img, _ = cup_photo(seed=500 + i)
        if i % 2 == 0:
            img = np.clip(img.astype(int) + 40, 0, 255).astype(np.uint8)
        write_photo(src / f"IMG_{i:04d}.jpg", img)
    return src


def test_scorer_matches_training_embeddings(trained):
    cfg, _ = trained
    g = GoodScorer(cfg)
    assert g.name == "own_score_crop" and g.crop and g.trained_on_own
    f = sorted(cfg_path(cfg, "own_test").glob("own_*.jpg"))[0]
    rgb = load_rgb(f)
    res = g.score(rgb)
    crop, how = cup_crop(rgb, cfg)
    assert res.how == how and np.array_equal(res.crop, crop)
    assert 0 <= res.p_good <= 1 and res.good == (res.p_good >= 0.5) and res.score_pred is not None
    assert res.seen.whole_id == f.stem and res.seen.whole == pytest.approx(1.0, abs=1e-6)  # recognised
    assert res.seen.crop == pytest.approx(1.0, abs=1e-6)  # (thresholds are above 1 in this test config)
    assert g.bundle["train_own_sha256"] and len(g.reference()["ids"]) == 12


def test_near_copy_rules(cfg):
    import importlib.util as iu
    spec = iu.spec_from_file_location("field_test", REPO_ROOT / "scripts" / "field_test.py")
    ft = iu.module_from_spec(spec)
    spec.loader.exec_module(ft)
    c = {**cfg, "external": {**cfg["external"], "dup_cosine": 0.93, "crop_dup_cosine": 0.97}}
    assert Seen(0.95, "a").is_training(c) and not Seen(0.90, "a", 0.96, "b").is_training(c)
    s = Seen(0.88, "a", 0.99, "b")                   # zoomed-in copy: the whole photo differs, the crop doesn't
    assert s.is_training(c) and s.nearest_id == "b"
    Xw = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    Xc = np.array([[1.0, 0], [1.0, 0.01], [0, 1.0]])
    g = ft.field_groups(Xw, Xc, c)                   # a wide and a close shot of one cup: one group
    assert g[0] == g[1] != g[2]


def test_scorer_refuses_changed_crop_settings(trained, project):
    p = project / "configs" / "default.yaml"
    c = yaml.safe_load(p.read_text())
    c["external"]["crop_min_confidence"] = 0.9
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ModelUnavailable, match="crop settings"):
        GoodScorer(load_config(p))
    with pytest.raises(ModelUnavailable, match="not found"):
        GoodScorer(load_config(p), "no_such_model")


def test_field_flow_is_blind_frozen_and_new_cups_only(trained, project, tmp_path):
    cfg, src_train = trained
    src = new_cups(tmp_path)
    first_training = sorted(src_train.glob("*.jpg"))[0]
    (src / "copy_of_training.jpg").write_bytes(first_training.read_bytes())  # not a new cup
    stored = sorted(cfg_path(cfg, "own_test").glob("own_*.jpg"))[1]
    (src / "copy_of_stored.jpg").write_bytes(stored.read_bytes())             # nor is the repo's copy

    r = run_script("scripts/field_test.py", project, "--add", str(src))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "in training set: 2" in r.stdout and "Added 6 photo(s)" in r.stdout
    assert "6 still need score_A and score_B" in r.stdout and "AUC" not in r.stdout   # nothing revealed before scoring
    field = project / "data" / "field_test"
    ids = sorted(q.stem for q in field.glob("own_*.jpg"))
    assert len(ids) == 6 and not set(ids) & {q.stem for q in cfg_path(cfg, "own_test").glob("own_*.jpg")}
    prov = (field / "PROVENANCE.txt").read_text() + (field / "MANIFEST.csv").read_text()
    assert "IMG_" not in prov and str(src) not in prov and "copy_of" not in prov   # nothing identifying
    preds_p = project / "results" / "field" / "predictions.csv"
    preds = pd.read_csv(preds_p)
    assert sorted(preds["dev_id"]) == ids and preds["p_good"].between(0, 1).all()
    sha = GoodScorer(cfg).sha
    assert set(preds["model_sha256"]) == {sha}
    assert len(list((project / "results" / "qa" / "field").glob("score_sheet_*.jpg"))) == 1
    before = preds_p.read_bytes()

    r = run_script("scripts/field_test.py", project)                       # nothing new: nothing changes
    assert r.returncode == 0 and "Predicted" not in r.stdout and preds_p.read_bytes() == before

    scores_p = project / "labels" / "field_test_scores.csv"
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    assert list(s.columns) == ["dev_id", "score_A", "score_B"] and len(s) == 6
    s["score_A"] = ["8", "2", "7", "3", "9", "1"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/field_test.py", project)                       # Rater B hasn't scored: still blind
    assert r.returncode == 0 and "6 still need score_A and score_B" in r.stdout and "AUC" not in r.stdout
    r = run_script("scripts/field_test.py", project, "--restart")          # scores exist: no redoing predictions
    assert r.returncode == 1 and "already have scores" in r.stderr and preds_p.read_bytes() == before
    s["score_B"] = ["7", "3", "8", "2", "9", ""]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/field_test.py", project)
    assert r.returncode == 0 and "1 still need" in r.stdout and "AUC" not in r.stdout
    s["score_B"] = ["7", "3", "8", "2", "9", "2"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/field_test.py", project)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "ROC AUC" in r.stdout and "permutation p" in r.stdout and "cross-validated on the training" in r.stdout
    t = pd.read_csv(project / "results" / "tables" / "X4_field.csv").set_index("metric")
    assert t.at["ROC AUC", "n"] == 6 and 0 <= t.at["ROC AUC", "estimate"] <= 1 and 0 < t.at["ROC AUC", "p_value"] <= 1
    rec = json.loads((project / "results" / "field_test.json").read_text())
    assert rec["model_sha256"] == sha and rec["n_good"] == 3 and rec["n_not"] == 3
    assert rec["cross_validated_before"]["auc"] is not None and rec["label_changes_after_results"] == 0
    assert "score_A vs score_B: Spearman" in t.index

    s["score_A"] = ["8", "2", "7", "3", "9", "9"]                          # labels changed after seeing results
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/field_test.py", project)
    assert r.returncode == 1 and "changed after the results" in r.stderr
    r = run_script("scripts/field_test.py", project, "--labels-changed")
    assert r.returncode == 0 and "changed 1 time(s)" in r.stdout
    assert json.loads((project / "results" / "field_test.json").read_text())["label_changes_after_results"] == 1
    log = json.loads((project / "results" / "field" / "log.json").read_text())
    assert [e["event"] for e in log] == ["predicted", "evaluated", "evaluated"]
    assert (project / "results" / "figures" / "X4_field.png").exists()
    assert preds_p.read_bytes() == before                                   # predictions were never rewritten

    import joblib                                                           # a different model: refused
    mp = cfg_path(cfg, "models_dir") / "own_score_crop.joblib"
    b, original = joblib.load(mp), mp.read_bytes()
    joblib.dump({**b, "created": "later"}, mp)
    r = run_script("scripts/field_test.py", project)
    assert r.returncode == 1 and "has changed" in r.stderr and preds_p.read_bytes() == before
    mp.write_bytes(original)                                                # the frozen model again
    assert GoodScorer(cfg).sha == sha
    gone = field / f"{ids[0]}.jpg"                                          # a predicted cup can't drop out
    data = gone.read_bytes()
    gone.unlink()
    r = run_script("scripts/field_test.py", project, "--labels-changed")
    assert r.returncode == 1 and "no longer in" in r.stderr
    gone.write_bytes(data)


def test_field_refuses_the_training_folder(trained, project, tmp_path):
    cfg, _ = trained
    for src in (cfg_path(cfg, "own_test"), project / "data"):               # the folder, or one containing it
        r = run_script("scripts/field_test.py", project, "--add", str(src))
        assert r.returncode == 1 and "is or contains" in r.stderr
    assert run_script("scripts/field_test.py", project, "--add", str(new_cups(tmp_path, 2))).returncode == 0
    r = run_script("scripts/import_dev.py", project, "--own", str(project / "data" / "field_test"))
    assert r.returncode == 1 and "field-test photos" in r.stderr          # field cups never become training cups


def test_demo_good_card(trained):
    cfg, _ = trained
    demo = _demo()
    g = GoodScorer(cfg)
    res = GoodResult(0.71, True, "rim", None, np.zeros((8, 8, 3), np.uint8), seen=Seen(0.2, "own_x", 0.3, "own_x"))
    h = demo.render_good(res, g)
    assert "Leans good" in h and "0.71" in h and "not a test" not in h and "ROC AUC" in h and "chance" in h
    seen = GoodResult(0.2, False, "centre", None, res.crop, seen=Seen(0.5, "own_x", 0.999, "own_abc"))
    h = demo.render_good(seen, SimpleNamespace(cfg={**cfg, "external": {**cfg["external"], "dup_cosine": 0.93, "crop_dup_cosine": 0.97}},
                                               cv_summary=lambda: None))
    assert "Leans not good" in h and "not a test" in h and "own_abc" in h and "rim not found" in h
    assert "No cross-validation results" in h
    h = demo.render_good(GoodResult(0.6, True, "rim", None, res.crop, seen_error="data/own_test is empty"), g)
    assert "Couldn't check" in h
    h = demo.render_good(GoodResult(0.6, True, "rim", None, res.crop, score_pred=5.5), g)
    assert "5.5" not in h                                   # a shrunken predicted score would mislead
    assert demo.build_ui(cfg, None, [], good=g) is not None
