"""Figures F1-F8, table T1 and the report skeleton (build step 11)."""

from __future__ import annotations

import re

import pandas as pd
import pytest
from conftest import run_script
from fake import fake_study, small_grids
from PIL import Image
from synth import cup_photo

from latte.io import REPO_ROOT, cfg_path, load_config, read_cup_log

FIGS = ["F1_pipeline", "F2_examples", "F3_agreement", "F4_feature_validity", "F5_task_a", "F6_confusion",
        "F7_importance", "F8_features_by_milk"]


@pytest.fixture
def study_with_photos(project):
    small_grids(project)
    cfg = load_config(project / "configs" / "default.yaml")
    truth = fake_study(cfg, n_sessions=4, per_session=12)
    log = read_cup_log(cfg_path(cfg, "cup_log")).set_index("cup_id")
    raw = cfg_path(cfg, "raw")
    raw.mkdir(parents=True, exist_ok=True)
    for i, cup in enumerate(truth.index):
        blur = 2.5 if log.at[cup, "milk_condition"] == "thick" else 0.8
        Image.fromarray(cup_photo(w=640, h=480, blur=blur, seed=i)[0]).save(raw / f"{cup}.jpg", quality=90)
    return cfg


def test_all_figures_and_t1(project, study_with_photos):
    cfg = study_with_photos
    assert run_script("scripts/train_eval.py", project, "--exp", "E0,E1,E2,E3,E4").returncode == 0
    assert run_script("scripts/agreement.py", project).returncode == 0
    r = run_script("scripts/make_figures.py", project)
    assert r.returncode == 0, r.stderr
    figs = cfg_path(cfg, "figures_dir")
    for f in FIGS:
        with Image.open(figs / f"{f}.png") as im:
            dpi = im.info.get("dpi", (0, 0))[0]
            assert round(dpi) == 300, f
            assert abs(im.size[0] - 1050) <= 2, (f, im.size)  # exactly one 3.5 in column at 300 dpi
    t1 = pd.read_csv(cfg_path(cfg, "tables_dir") / "T1_dataset.csv")
    total = t1[t1["milk_condition"] == "total"].iloc[0]
    assert total["photographed"] == 48 and total["usable"] == 48 and total["labelled_by_both"] == 48
    assert total["sessions"] == 4 and len(t1) == 7
    for tex in cfg_path(cfg, "tables_dir").glob("*.tex"):  # generated tables carry no report text
        body = tex.read_text()
        assert "\\caption" not in body and "\\begin{table" not in body, tex.name
        prose = [line for line in body.splitlines() if line and not line.startswith(("%", "\\")) and "&" not in line]
        assert prose == [], (tex.name, prose)  # only comments, commands and table rows

    # The data change after make train: run-based figures refuse rather than mix old and new data.
    log = read_cup_log(cfg_path(cfg, "cup_log"))
    log.loc[log["cup_id"] == "S01-C01", "usable"] = "n"
    from latte.io import write_cup_log

    write_cup_log(log, cfg_path(cfg, "cup_log"))
    r = run_script("scripts/make_figures.py", project)
    assert r.returncode == 0 and r.stdout.count("older data") >= 3
    for f in ("F5_task_a", "F6_confusion", "F7_importance"):
        assert not (cfg_path(cfg, "figures_dir") / f"{f}.png").exists()


def test_missing_inputs_skip_and_remove_stale_figures(project, cfg):
    figs = cfg_path(cfg, "figures_dir")
    figs.mkdir(parents=True)
    (figs / "F5_task_a.png").write_bytes(b"old")
    r = run_script("scripts/make_figures.py", project)
    assert r.returncode == 0, r.stderr
    assert "0/8 figures" in r.stdout and "make train" in r.stdout and "make features" in r.stdout
    assert not (figs / "F5_task_a.png").exists()


def test_report_has_the_course_sections_and_existing_assets():
    """The course asks for Introduction, Related Work, Methods, Results, Conclusion and References."""
    tex = (REPO_ROOT / "report" / "main.tex").read_text()
    sections = re.findall(r"\\section\{([^}]*)\}", tex)
    assert sections == ["Introduction", "Related Work", "Methods", "Results", "Conclusion"]
    assert "\\bibliography{refs}" in tex
    for path in re.findall(r"\{(\.\./results/[^}]+)\}", tex):  # every table and figure the report uses exists
        assert (REPO_ROOT / "report" / path).resolve().exists(), path


