"""make train-ext: the good / not-good classifier on the external set, with a tiny random-weights model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import run_script, write_photo
from synth import cup_photo

from latte.io import REPO_ROOT, cfg_path


def _module():
    spec = importlib.util.spec_from_file_location("train_external", REPO_ROOT / "scripts" / "train_external.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def small_config(project: Path) -> None:
    p = project / "configs" / "default.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["embed"].update({"model": "resnet18", "pretrained": False, "threads": 2, "rotations": [0]})
    cfg["external"].update({"repeats": 2, "permutations": 3, "bootstrap_n": 50, "outer_folds": 3, "inner_folds": 2,
                            "dup_cosine": 1.01,  # random-weight embeddings all look alike
                            "rf_labels": "set"})  # the fake Roboflow set has no team scores
    cfg["grids"]["logreg_C"] = [0.1, 1.0]
    p.write_text(yaml.safe_dump(cfg))


def fake_set(cfg: dict, n: int = 18) -> Path:
    folder = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    rows = []
    for i in range(n):
        img, _ = cup_photo(seed=i)
        good = i % 2 == 0
        if good:
            img = np.clip(img.astype(int) + 40, 0, 255).astype(np.uint8)
        write_photo(folder / f"img{i:02d}.jpg", img)
        rows.append({"dev_id": f"img{i:02d}", "score": 8 if good else 3, "split": "train"})
    pd.DataFrame(rows).to_csv(folder / "SCORES.csv", index=False)
    return folder


def test_train_external_end_to_end(project, cfg):
    small_config(project)
    fake_set(cfg)
    r = run_script("scripts/train_external.py", project)
    assert r.returncode == 0, r.stderr + r.stdout
    t = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_external_good.csv").set_index("metric")
    assert {"balanced accuracy", "ROC AUC"} <= set(t.index)
    perm = [m for m in t.index if m.startswith("permutation test")]
    assert len(perm) == 1 and 0 < t.at[perm[0], "p_value"] <= 1
    b = t.loc["balanced accuracy"]
    assert 0 <= b["estimate"] <= 1 and b["ci_low"] <= b["ci_high"] and 0 <= b["per_repeat_mean"] <= 1
    oof = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_external_oof.csv")
    assert len(oof) == 18 and oof["p_good"].between(0, 1).all()
    rec = json.loads((cfg_path(cfg, "tables_dir").parent / "external_good.json").read_text())  # strict JSON
    assert rec["n"] == 18 and rec["n_good"] == 9 and rec["params"]["good_threshold"] == 6
    assert (cfg_path(cfg, "figures_dir") / "X1_external.png").exists()
    assert (cfg_path(cfg, "models_dir") / "external_good.joblib").exists()
    assert list((cfg_path(cfg, "dev_external") / "latte-art-hearts").glob("emb_*.npz"))
    r2 = run_script("scripts/train_external.py", project)  # second run reuses the cache
    assert r2.returncode == 0 and "Embedding" not in r2.stdout


def test_train_external_needs_scores(project, cfg):
    small_config(project)
    folder = fake_set(cfg)
    (folder / "SCORES.csv").unlink()
    r = run_script("scripts/train_external.py", project)
    assert r.returncode == 1 and "--keep-scores" in r.stderr


def test_train_external_needs_both_classes(project, cfg):
    small_config(project)
    folder = fake_set(cfg)
    s = pd.read_csv(folder / "SCORES.csv")
    s["score"] = 9
    s.to_csv(folder / "SCORES.csv", index=False)
    r = run_script("scripts/train_external.py", project)
    assert r.returncode == 1 and "in each class" in r.stderr


def test_duplicate_groups_merge_near_copies():
    mod = _module()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 32))
    X[3] = X[0] + 0.01 * rng.normal(size=32)  # a near-copy of photo 0
    g = mod.duplicate_groups(X, 0.95)
    assert g[0] == g[3] and len(np.unique(g)) == 4


def test_group_bootstrap_keeps_groups_together():
    # Group 0 is a mis-ranked pair, group 1 a well-ranked pair. Resampling whole groups can only give
    # AUC 0 (group 0 alone), 1 (group 1 alone) or 0.5 (both); resampling single photos would give others.
    mod = _module()
    y = np.array([1, 0, 1, 0])
    prob = np.array([0.9, 0.95, 0.8, 0.1])
    vals = mod.group_bootstrap(y, prob, np.array([0, 0, 1, 1]), 300, 42, values=True)
    assert set(np.round(vals["auc"], 6)) <= {0.0, 0.5, 1.0} and len(vals["auc"]) == 300


def test_embedding_cache_never_mixes_models(project, cfg):
    """A cache written by the fallback model is redone once the configured model loads."""
    mod = _module()
    small_config(project)
    from latte.io import load_config
    cfg = load_config(project / "configs" / "default.yaml")
    folder = fake_set(cfg, n=4)
    df = mod.load_set(folder, 6)
    hashes = [mod.file_hash(p) for p in df["path"]]
    tag = "resnet18_random_rot0"
    np.savez(folder / f"emb_{tag}.npz", hashes=np.array(sorted(hashes[:3])), emb=np.ones((3, 2048), np.float32),
             model=np.array("resnet50.tv_in1k"))  # 3 of 4 photos, from the fallback
    X, used, how = mod.embeddings(df, folder, cfg)
    assert used == "resnet18" and X.shape == (4, 512)
    with np.load(folder / f"emb_{tag}.npz") as z:
        assert str(z["model"]) == "resnet18" and z["emb"].shape == (4, 512)


def test_train_external_stops_when_duplicates_collapse_the_groups(project, cfg):
    small_config(project)
    p = project / "configs" / "default.yaml"
    c = yaml.safe_load(p.read_text())
    c["external"]["dup_cosine"] = 0.0  # everything is one group
    p.write_text(yaml.safe_dump(c))
    fake_set(cfg)
    r = run_script("scripts/train_external.py", project)
    assert r.returncode == 1 and "near-duplicates" in r.stderr


def own_photos(tmp_path: Path, n: int = 6) -> Path:
    src = tmp_path / "phone"
    for i in range(n):
        img, _ = cup_photo(seed=100 + i)
        if i % 2 == 0:
            img = np.clip(img.astype(int) + 40, 0, 255).astype(np.uint8)
        write_photo(src / f"IMG_{i:04d}.jpg", img)
    (src / "IMG_9999.HEIC").write_bytes(b"heic")
    return src


def test_own_test_flow(project, cfg, tmp_path):
    small_config(project)
    fake_set(cfg)
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 1 and "make train-ext first" in r.stderr
    r = run_script("scripts/train_external.py", project)
    assert r.returncode == 0, r.stderr
    assert "no photos in data/own_test" in r.stdout

    r = run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert "HEIC" in r.stdout
    own = cfg_path(cfg, "own_test")
    ids = sorted(p.stem for p in own.glob("*.jpg"))
    assert len(ids) == 6 and all(i.startswith("own_") for i in ids)
    prov, man = (own / "PROVENANCE.txt").read_text(), (own / "MANIFEST.csv").read_text()
    assert "Own test photos" in prov and "phone" not in prov and "IMG_" not in prov + man  # nothing identifying
    # Re-importing the same folder adds nothing and keeps the ids; a new photo is added.
    r = run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path)))
    assert r.returncode == 0 and "already imported: 6" in r.stdout
    assert sorted(p.stem for p in own.glob("*.jpg")) == ids

    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 0 and "none scored yet" in r.stdout
    assert len(list((cfg_path(cfg, "qa_dir") / "own").glob("score_sheet_*.jpg"))) == 1
    scores_p = cfg_path(cfg, "own_test_scores")
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    assert list(s.columns) == ["dev_id", "score_A", "score_B"] and len(s) == 6

    truth = {}  # dev_id -> was the photo brightened (a "good" one in own_photos)?
    from PIL import Image
    for d in s["dev_id"]:
        with Image.open(own / f"{d}.jpg") as im:
            truth[d] = float(np.asarray(im).mean())
    order = sorted(truth, key=truth.get, reverse=True)    # brightest first
    a_scores = dict(zip(order, ["8.0", "9", "7", "3", "2", ""]))   # spreadsheet-style "8.0"; last not scored
    b_scores = dict(zip(order, ["7", "", "5", "4", "3", ""]))
    s["score_A"] = s["dev_id"].map(a_scores)
    s["score_B"] = s["dev_id"].map(b_scores)
    s["notes"] = "kept"                                 # extra columns survive
    s.loc[len(s)] = [""] * len(s.columns)               # a blank spreadsheet row
    s.to_csv(scores_p, index=False, encoding="utf-8-sig")
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 0, r.stderr
    assert "5 scored by the team, 1 not yet" in r.stdout and "3 good, 2 not" in r.stdout
    t = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_owntest.csv")
    team = t[t["labels"] == "team"].set_index("metric")
    assert team.at["balanced accuracy", "n"] == 5 and 0 <= team.at["ROC AUC", "estimate"] <= 1
    assert team.at["score_A vs score_B: same good / not-good call", "n"] == 4   # photos with both scores
    assert "claude" not in set(t["labels"])
    p = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_owntest_preds.csv")
    assert p.set_index("dev_id").at[order[2], "good_team"] == 1       # mean (7 + 5) / 2 = 6 >= 6
    rec = json.loads((cfg_path(cfg, "tables_dir").parent / "external_owntest.json").read_text())
    assert rec["labels"]["team"]["n"] == 5
    assert (cfg_path(cfg, "figures_dir") / "X1_owntest.png").exists()
    assert "notes" in pd.read_csv(scores_p).columns
    # Starting over removes the photos; the stale results go too.
    for q in own.glob("*.jpg"):
        q.unlink()
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 0 and "Removed 4 earlier own-test output(s)" in r.stdout
    assert not (cfg_path(cfg, "tables_dir") / "X1_owntest.csv").exists()


def test_own_test_rejects_bad_scores(project, cfg, tmp_path):
    small_config(project)
    fake_set(cfg)
    assert run_script("scripts/train_external.py", project).returncode == 0
    assert run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path, 2))).returncode == 0
    run_script("scripts/train_external.py", project, "--test-only")
    scores_p = cfg_path(cfg, "own_test_scores")
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    s["score_A"] = ["7.5", "3"]  # not a whole number
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 1 and "whole number from 1 to 10" in r.stderr


def test_own_import_keeps_same_named_photos_from_two_phones(project, cfg, tmp_path):
    src = tmp_path / "phones"
    for who, seed in (("alice", 1), ("bob", 2)):
        img, _ = cup_photo(seed=seed)
        write_photo(src / who / "IMG_0001.jpg", img)
    r = run_script("scripts/import_dev.py", project, "--own", str(src))
    assert r.returncode == 0, r.stderr
    assert len(list(cfg_path(cfg, "own_test").glob("own_*.jpg"))) == 2


def test_own_import_refuses_roboflow_files(project, tmp_path):
    img, _ = cup_photo()
    write_photo(tmp_path / "x" / "heart02_jpg.rf.abc123.jpg", img)
    r = run_script("scripts/import_dev.py", project, "--own", str(tmp_path / "x"))
    assert r.returncode == 1 and "Roboflow" in r.stderr


def test_own_test_reports_claude_scores_separately(project, cfg, tmp_path):
    """An AI rater's column is reported on its own and never mixed into the team's labels."""
    small_config(project)
    fake_set(cfg)
    assert run_script("scripts/train_external.py", project).returncode == 0
    assert run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path))).returncode == 0
    run_script("scripts/train_external.py", project, "--test-only")
    scores_p = cfg_path(cfg, "own_test_scores")
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    s["score_claude"] = ["8", "3", "7", "2", "9", "4"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 0, r.stderr
    assert "The team hasn't scored yet: only Claude's (AI) scores were used" in r.stdout
    t = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_owntest.csv")
    assert set(t["labels"]) == {"claude"}
    assert (cfg_path(cfg, "figures_dir") / "X1_owntest_claude.png").exists()
    assert not (cfg_path(cfg, "figures_dir") / "X1_owntest.png").exists()
    # Once the team scores, both are reported, plus their agreement; the team's labels don't include Claude's.
    s["score_A"] = ["8", "2", "8", "3", "9", "3"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--test-only")
    t = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_owntest.csv")
    assert {"team", "claude", "team vs claude"} <= set(t["labels"])
    p = pd.read_csv(cfg_path(cfg, "tables_dir") / "X1_owntest_preds.csv")
    assert (p["team_score"] == pd.to_numeric(s["score_A"]).to_numpy()).all()
    s["score_claude"] = ["8", "x", "7", "2", "9", "4"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 1 and "score_claude" in r.stderr


def test_train_own_combines_sets_and_uses_team_scores_only(project, cfg, tmp_path):
    small_config(project)
    fake_set(cfg)
    assert run_script("scripts/train_external.py", project).returncode == 0
    roboflow_model = (cfg_path(cfg, "models_dir") / "external_good.joblib").read_bytes()
    assert run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path, 8))).returncode == 0
    run_script("scripts/train_external.py", project, "--test-only")
    scores_p = cfg_path(cfg, "own_test_scores")
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    s["score_claude"] = "9"                       # an AI rater's column must never become a label
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--with-own")
    assert r.returncode == 1 and "have a team score" in r.stderr   # Claude's scores alone aren't enough

    s["score_A"] = ["8", "3", "9", "2", "7", "4", "8", "2"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--with-own")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "18 Roboflow + 8 own" in r.stdout and "4 good, 4 not by the team's scores" in r.stdout
    t = pd.read_csv(cfg_path(cfg, "tables_dir") / "X2_combined.csv")
    assert {"all", "own", "roboflow"} <= set(t["photos"])
    assert t[t["metric"].str.startswith("permutation")]["photos"].tolist() == ["all", "own"]
    oof = pd.read_csv(cfg_path(cfg, "tables_dir") / "X2_combined_oof.csv")
    own = oof[oof["source"] == "own"].set_index("dev_id")
    assert (own["score"] == pd.to_numeric(s.set_index("dev_id")["score_A"]).loc[own.index]).all()
    assert (cfg_path(cfg, "models_dir") / "latte_good.joblib").exists()
    assert (cfg_path(cfg, "models_dir") / "external_good.joblib").read_bytes() == roboflow_model  # untouched
    assert (cfg_path(cfg, "figures_dir") / "X2_combined_own.png").exists()
    json.loads((cfg_path(cfg, "tables_dir").parent / "external_combined.json").read_text())


def test_permute_by_group_moves_whole_groups():
    mod = _module()
    rng = np.random.default_rng(0)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 4, 5])
    y = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0])
    for _ in range(50):
        p = mod.permute_by_group(y, groups, rng)
        for g in (0, 1, 2):
            assert len(set(p[groups == g])) == 1          # shots of one cup keep one label
        assert p.sum() == y.sum()                         # class counts kept
    mask = np.array([True] * 6 + [False] * 3)
    p = mod.permute_by_group(y, groups, rng, mask=mask)
    assert (p[~mask] == y[~mask]).all()


def test_crop_mode_and_own_only(project, cfg, tmp_path):
    small_config(project)
    fake_set(cfg)
    r = run_script("scripts/train_external.py", project, "--crop")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "Cup crops:" in r.stdout
    tables, models = cfg_path(cfg, "tables_dir"), cfg_path(cfg, "models_dir")
    assert (tables / "X1_external_good_crop.csv").exists() and (models / "external_good_crop.joblib").exists()
    assert not (tables / "X1_external_good.csv").exists()          # whole-photo outputs untouched
    oof = pd.read_csv(tables / "X1_external_oof_crop.csv")
    assert set(oof["input"]) <= {"rim", "centre"}
    import joblib
    assert joblib.load(models / "external_good_crop.joblib")["crop"] is True

    assert run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path, 12))).returncode == 0
    run_script("scripts/train_external.py", project, "--test-only", "--crop")
    scores_p = cfg_path(cfg, "own_test_scores")
    s = pd.read_csv(scores_p, dtype=str, keep_default_na=False)
    s["score_A"] = ["8", "3", "9", "2", "7", "4", "8", "2", "9", "3", "7", "1"]
    s.to_csv(scores_p, index=False)
    r = run_script("scripts/train_external.py", project, "--test-only", "--crop")
    assert r.returncode == 0, r.stderr
    assert "Own test (cup crops)" in r.stdout and (tables / "X1_owntest_crop.csv").exists()
    r = run_script("scripts/train_external.py", project, "--test-only")
    assert r.returncode == 1 and "make train-ext first" in r.stderr  # no whole-photo model was trained

    p = project / "configs" / "default.yaml"
    c = yaml.safe_load(p.read_text())
    c["external"]["outer_folds"] = 2                                # 12 photos: 6 good, 6 not
    p.write_text(yaml.safe_dump(c))
    r = run_script("scripts/train_external.py", project, "--with-own", "--own-only", "--crop")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "0 Roboflow + 12 own" in r.stdout
    t = pd.read_csv(tables / "X3_own_crop.csv")
    assert set(t["photos"]) == {"own"} and (models / "own_good_crop.joblib").exists()
    before = (models / "own_good_crop.joblib").read_bytes()
    r = run_script("scripts/train_external.py", project, "--with-own", "--own-only", "--crop", "--regress")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "Predicted vs actual score" in r.stdout
    t = pd.read_csv(tables / "X3_own_crop_score.csv")
    assert set(t["metric"]) >= {"ROC AUC", "balanced accuracy"} and t["p_value"].notna().any()
    oof = pd.read_csv(tables / "X3_own_crop_score_oof.csv")
    assert oof["score_pred"].notna().all() and oof["p_good"].between(0, 1).all()
    b = joblib.load(models / "own_score_crop.joblib")
    assert b["crop"] is True and hasattr(b["pipeline"], "predict_score") and b["target"].startswith("1-10")
    rec = json.loads((tables.parent / "own_only_crop_score.json").read_text())
    assert rec["target"].startswith("1-10") and "final_alpha" in rec and "alpha_chosen_counts" in rec
    assert (models / "own_good_crop.joblib").read_bytes() == before   # the classifier is left alone
    r = run_script("scripts/train_external.py", project, "--regress")
    assert r.returncode == 1 and "--with-own" in r.stderr
    r = run_script("scripts/train_external.py", project, "--own-only")
    assert r.returncode == 1 and "--with-own" in r.stderr
    c = yaml.safe_load(p.read_text())
    c["external"]["crop_min_confidence"] = 0.9                     # crop settings changed after training
    p.write_text(yaml.safe_dump(c))
    r = run_script("scripts/train_external.py", project, "--test-only", "--crop")
    assert r.returncode == 1 and "crop settings" in r.stderr


def test_team_scores_for_the_roboflow_photos(project, cfg, tmp_path):
    """make devscores, then external.rf_labels: team trains on the team's scores, never the set's."""
    small_config(project)
    folder = fake_set(cfg)
    assert run_script("scripts/import_dev.py", project, "--own", str(own_photos(tmp_path, 12))).returncode == 0
    ids = sorted(q.stem for q in cfg_path(cfg, "own_test").glob("own_*.jpg"))
    scores_p = cfg_path(cfg, "own_test_scores")
    scores_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"dev_id": ids, "score_A": ["8", "3"] * 6, "score_B": ""}).to_csv(scores_p, index=False)

    r = run_script("scripts/train_external.py", project, "--dev-sheets")
    assert r.returncode == 0, r.stderr + r.stdout
    team_p = project / "labels" / "dev_team_scores.csv"
    assert not (folder / "TEAM_SCORES.csv").exists()
    t = pd.read_csv(team_p, dtype=str, keep_default_na=False)
    assert list(t.columns) == ["number", "dev_id", "score_A", "score_B"] and len(t) == 18
    assert list(t["number"]) == [str(i) for i in range(1, 19)]
    assert list(t["dev_id"]) != sorted(t["dev_id"])                              # shuffled, not the set's order
    sheets = sorted((project / "results" / "qa" / "dev" / "scores").glob("score_sheet_*.jpg"))
    assert len(sheets) == 2                                                      # 18 photos, 12 per sheet

    p = project / "configs" / "default.yaml"
    c = yaml.safe_load(p.read_text())
    c["external"]["rf_labels"] = "team"
    p.write_text(yaml.safe_dump(c))
    r = run_script("scripts/train_external.py", project, "--with-own", "--regress")
    assert r.returncode == 1 and "18 of 18 Roboflow photos have no team score" in r.stderr

    set_scores = pd.read_csv(folder / "SCORES.csv").set_index("dev_id")["score"]
    t["score_A"] = [str(11 - int(set_scores[d])) for d in t["dev_id"]]          # the team disagrees with the set
    t.to_csv(team_p, index=False)
    r = run_script("scripts/train_external.py", project, "--with-own", "--regress")
    assert r.returncode == 0, r.stderr + r.stdout
    tables = cfg_path(cfg, "tables_dir")
    oof = pd.read_csv(tables / "X2_combined_score_team_oof.csv")
    rf = oof[oof["source"] == "roboflow"].set_index("dev_id")
    assert all(rf.at[d, "score"] == 11 - set_scores[d] for d in rf.index)        # the team's scores were used
    rec = json.loads((tables.parent / "external_combined_score_team.json").read_text())
    assert rec["roboflow_labels"].startswith("team")
    assert (cfg_path(cfg, "models_dir") / "latte_score_team.joblib").exists()
    assert not (tables / "X2_combined_score.csv").exists()                       # set-label outputs untouched
    c["external"]["rf_labels"] = "mine"
    p.write_text(yaml.safe_dump(c))
    r = run_script("scripts/train_external.py", project, "--with-own")
    assert r.returncode == 1 and "must be 'set' or 'team'" in r.stderr


def test_agreement_rows_kappa_ceiling_and_cup_cis():
    te = _module()
    a = pd.Series([1, 2, 8, 9, 3, 7, 2, 8, 9, 1, 6, 4], dtype=float)
    rows = {r["metric"].split(": ", 1)[1]: r for r in te.agreement_rows(a, a, 6, "team", "A vs A")}
    assert rows["Spearman"]["estimate"] == pytest.approx(1.0)
    assert rows["Cohen's kappa, good / not-good"]["estimate"] == pytest.approx(1.0)
    assert rows["quadratic weighted kappa, 1-10 scores"]["estimate"] == pytest.approx(1.0)
    assert rows["mean difference (second minus first)"]["estimate"] == 0
    assert rows["first's score ranks second's good / not-good: ROC AUC"]["estimate"] == pytest.approx(1.0)

    b = (a + 1).clip(upper=10)                                   # a rater who scores one point higher
    b[3] = np.nan                                                # photos missing either score are left out
    groups = np.repeat(np.arange(6), 2)                          # 6 cups, 2 shots each
    rows = {r["metric"].split(": ", 1)[1]: r
            for r in te.agreement_rows(a, b, 6, "team", "A vs B", groups, 200, 0)}
    d = rows["mean difference (second minus first)"]
    assert d["n"] == 11 and d["estimate"] == pytest.approx(1.0, abs=0.01) and d["ci_low"] <= d["estimate"] <= d["ci_high"]
    k = rows["quadratic weighted kappa, 1-10 scores"]
    assert 0.5 < k["estimate"] < 1 and np.isfinite(k["ci_low"])
    assert te.agreement_rows(a[:1], b[:1], 6, "team", "x") == []
    half = a + 0.5                                               # a mean of two raters: only weighted kappa rounds
    rows = {r["metric"].split(": ", 1)[1]: r for r in te.agreement_rows(a, half, 6, "team", "A vs mean")}
    assert rows["mean difference (second minus first)"]["estimate"] == pytest.approx(0.5)
    assert rows["Spearman"]["estimate"] == pytest.approx(1.0)
