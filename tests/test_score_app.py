"""app/score.py: one-photo-at-a-time 1-10 scoring into a scores file."""

from __future__ import annotations

import importlib.util

import pandas as pd
import pytest
from conftest import write_photo
from synth import cup_photo

from latte.io import REPO_ROOT, cfg_path


def _app():
    spec = importlib.util.spec_from_file_location("score_app", REPO_ROOT / "app" / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dev_set(cfg):
    folder = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    ids = [f"img{i:02d}" for i in range(5)]
    for i, d in enumerate(ids):
        write_photo(folder / f"{d}.jpg", cup_photo(seed=i)[0])
    cfg_path(cfg, "dev_team_scores").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"number": range(1, 6), "dev_id": ids, "score_A": ["", "7", "", "", ""],
                  "score_B": ["3", "", "", "", ""]}).to_csv(cfg_path(cfg, "dev_team_scores"), index=False)
    return folder


def test_scores_are_saved_and_resume_at_the_first_unscored(cfg, dev_set):
    app = _app()
    path, folder = app.set_paths(cfg, "dev")
    assert path == cfg_path(cfg, "dev_team_scores") and folder == dev_set
    s = app.Sheet(path, folder, "A")
    assert s.first_unscored() == 0 and s.first_unscored(0) == 2      # photo 2 already has score_A
    s.write(0, "9")
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert t.loc[0, "score_A"] == "9" and t.loc[0, "score_B"] == "3"  # the other rater's column untouched
    assert list(t.columns) == ["number", "dev_id", "score_A", "score_B"]
    for i in (2, 3, 4):
        s.write(i, "5")
    assert s.first_unscored() is None
    assert app.Sheet(path, folder, "B").first_unscored() == 1


def test_refuses_a_changed_or_broken_file(cfg, dev_set):
    app = _app()
    path, folder = app.set_paths(cfg, "dev")
    s = app.Sheet(path, folder, "A")
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t.iloc[::-1].to_csv(path, index=False)                             # reordered behind the page's back
    with pytest.raises(RuntimeError, match="changed while scoring"):
        s.write(0, "4")
    (folder / "img03.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="aren't in"):
        app.Sheet(path, folder, "A")
    with pytest.raises(FileNotFoundError, match="make test-ext"):
        app.Sheet(cfg_path(cfg, "own_test_scores"), cfg_path(cfg, "own_test"), "A")


def test_page_builds_and_shows_no_scores(cfg, dev_set):
    app = _app()
    path, folder = app.set_paths(cfg, "dev")
    ui = app.build_ui(cfg, app.Sheet(path, folder, "A"), "A", "dev")
    assert ui is not None
    g = app.guide(cfg)
    assert "Contrast" in g and "Symmetry" in g and "1–10" in g
