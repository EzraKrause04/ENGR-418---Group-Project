"""make train-ext: the good / not-good classifier on the external set, with a tiny random-weights model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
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
                            "dup_cosine": 1.01})  # random-weight embeddings all look alike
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
    X, used = mod.embeddings(df, folder, cfg)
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
