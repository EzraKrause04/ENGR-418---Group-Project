"""Quick 1-10 scoring page: one photo at a time, one click per photo.

    make score                                   # Rater A scores the Roboflow hearts (labels/dev_team_scores.csv)
    make score ARGS="--rater B"                  # Rater B, same photos
    make score ARGS="--set own --rater B"        # the team's own photos (labels/own_test_scores.csv)

Sets:

- ``dev`` (default): the Roboflow photos in data/dev_external/<external.name>/
  (gitignored), scored into labels/dev_team_scores.csv (``make devscores``
  creates it; ids and scores only, committed).
- ``own``: data/own_test, scored into labels/own_test_scores.csv.

The page shows the photo (as pixels, so no file name reaches the browser) and
its number on the printed score sheets, never anyone's scores: not the set's
own scores, not the other rater's, not score_claude. Each click writes the
score straight to the file (atomically), so closing the tab loses nothing, and
the next start resumes at the first photo this rater hasn't scored.

Keys: 1-9 and 0 (= 10) score and move on, Left / Right go back and forward,
S skips (the photo stays unscored).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from latte.goodmodel import dev_team_scores_path, ext_params  # noqa: E402
from latte.io import DEFAULT_CONFIG, _atomic_write_csv, cfg_path, load_config  # noqa: E402
from latte.labels import parse_rubric_anchors  # noqa: E402

DIMS = ["contrast", "definition", "symmetry", "centring", "surface"]
PORT = 7866

CSS = """
#sc-progress { font-size: 1.1rem; font-weight: 600; }
.sc-btn button, button.sc-btn { font-size: 1.25rem !important; min-width: 0 !important; }
#sc-current { font-size: 1rem; }
#sc-keys { opacity: 0.75; font-size: 0.85rem; }
"""

KEYS_JS = """
<script>
(() => {
  const typing = (t) => t && (t.tagName === 'TEXTAREA' || t.tagName === 'INPUT');
  const click = (id) => document.getElementById(id)?.click();
  document.addEventListener('keydown', (e) => {
    if (typing(e.target) || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    if (/^[0-9]$/.test(e.key)) click('sc-' + (e.key === '0' ? '10' : e.key));
    else if (e.key === 'ArrowLeft') click('sc-prev');
    else if (e.key === 'ArrowRight') click('sc-next');
    else if (e.key === 's' || e.key === 'S') click('sc-skip');
    else return;
    e.preventDefault();
  });
})();
</script>
"""


def set_paths(cfg: dict[str, Any], which: str) -> tuple[Path, Path]:
    """(scores CSV, image folder) for a set."""
    if which == "own":
        return cfg_path(cfg, "own_test_scores"), cfg_path(cfg, "own_test")
    folder = cfg_path(cfg, "dev_external") / ext_params(cfg)["name"]
    return dev_team_scores_path(cfg), folder


class Sheet:
    """The scores file for one rater: read and written whole on every change."""

    def __init__(self, path: Path, folder: Path, rater: str):
        self.path, self.folder, self.col = path, folder, f"score_{rater}"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found" + (" (run make devscores first)" if "dev_team" in
                                                           path.name else " (run make test-ext first)"))
        df = self.read()
        if "dev_id" not in df.columns or self.col not in df.columns:
            raise ValueError(f"{path} needs the columns dev_id and {self.col}")
        missing = [d for d in df["dev_id"] if not (folder / f"{d}.jpg").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} photo(s) in {path.name} aren't in {folder}: {missing[0]} ...")
        self.ids = df["dev_id"].tolist()

    def read(self) -> pd.DataFrame:
        df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        df.columns = [c.strip() for c in df.columns]
        return df[df["dev_id"].str.strip() != ""].reset_index(drop=True)

    def scores(self) -> list[str]:
        df = self.read().set_index("dev_id")
        return [str(df.at[d, self.col]).strip() for d in self.ids]

    def write(self, i: int, value: str) -> None:
        df = self.read()
        if df["dev_id"].tolist() != self.ids:
            raise RuntimeError(f"{self.path.name} changed while scoring (rows added, removed or reordered). "
                               "Reload the page.")
        df.loc[i, self.col] = value
        _atomic_write_csv(df, self.path)

    def first_unscored(self, after: int = -1) -> int | None:
        s = self.scores()
        order = list(range(after + 1, len(s))) + list(range(0, after + 1))
        return next((i for i in order if s[i] == ""), None)


def guide(cfg: dict[str, Any]) -> str:
    anchors = parse_rubric_anchors(cfg_path(cfg, "rubric"), DIMS)
    lines = ["**Score the heart 1–10 overall**, the same way you scored your own cups. "
             "Look at (from `docs/rubric.md`):"]
    for d in DIMS:
        a = anchors.get(d, {})
        lines.append(f"- **{d.capitalize()}**: poor = {a.get('1', '?')}; good = {a.get('5', '?')}"
                     if a else f"- **{d.capitalize()}**")
    lines.append("\nIgnore the cup, table, hands and lighting; judge only the pattern. "
                 "Photos may be stretched or angled.")
    return "\n".join(lines)


def build_ui(cfg: dict[str, Any], sheet: Sheet, rater: str, which: str) -> gr.Blocks:
    n = len(sheet.ids)
    label = {"dev": "Roboflow hearts", "own": "our own photos"}[which]

    def pixels(i: int) -> Image.Image:
        with Image.open(sheet.folder / f"{sheet.ids[i]}.jpg") as im:
            return im.convert("RGB")

    def view(i: int | None, note: str = "") -> list[Any]:
        s = sheet.scores()
        done = sum(v != "" for v in s)
        if i is None:
            return [None, None, f"**All {n} photos scored by Rater {rater}.** You can close this tab.",
                    note, gr.update(interactive=True)]
        cur = f"Your score for this photo: **{s[i]}**" if s[i] else "Not scored yet"
        return [i, pixels(i), f"Photo {i + 1} of {n} · {done} scored · {n - done} left", cur + (f" · {note}"
                                                                                               if note else ""),
                gr.update(interactive=i > 0)]

    def start():
        return view(sheet.first_unscored())

    def score(i: int | None, v: int):
        if i is None:
            return view(None)
        sheet.write(i, str(v))
        nxt = sheet.first_unscored(i)
        return view(nxt, f"saved {v} for photo {i + 1}")

    def prev(i: int | None):
        return view(max(0, (n if i is None else i) - 1))

    def nxt(i: int | None):
        return view(None if i is None else min(n - 1, i + 1))

    def skip(i: int | None):
        if i is None:
            return view(None)
        j = sheet.first_unscored(i)
        return view(j if j != i else (i + 1) % n, f"skipped photo {i + 1}")

    with gr.Blocks(title=f"Latte Coach: score {label}", analytics_enabled=False) as ui:
        idx = gr.State(None)
        gr.Markdown(f"### Rater {rater} · {label} · scores go to `{sheet.path.name}`")
        with gr.Row():
            with gr.Column(scale=3):
                progress = gr.Markdown(elem_id="sc-progress")
                image = gr.Image(type="pil", format="png", interactive=False, show_label=False, height=560,
                                 buttons=["fullscreen"])
            with gr.Column(scale=2):
                current = gr.Markdown(elem_id="sc-current")
                with gr.Row():
                    b1 = [gr.Button(str(v), elem_id=f"sc-{v}", elem_classes=["sc-btn"], min_width=0)
                          for v in range(1, 6)]
                with gr.Row():
                    b2 = [gr.Button(str(v), elem_id=f"sc-{v}", elem_classes=["sc-btn"], min_width=0)
                          for v in range(6, 11)]
                with gr.Row():
                    prev_btn = gr.Button("← Previous", elem_id="sc-prev", interactive=False)
                    skip_btn = gr.Button("Skip", elem_id="sc-skip")
                    next_btn = gr.Button("Next →", elem_id="sc-next")
                gr.Markdown("Keys: **1–9**, **0** = 10 · **←/→** previous / next · **S** skip. "
                            "Clicking a score saves it and moves to the next unscored photo.", elem_id="sc-keys")
                gr.Markdown(guide(cfg))
        outs = [idx, image, progress, current, prev_btn]
        for v, b in zip(range(1, 11), b1 + b2):
            b.click(lambda i, v=v: score(i, v), [idx], outs)
        prev_btn.click(prev, [idx], outs)
        next_btn.click(nxt, [idx], outs)
        skip_btn.click(skip, [idx], outs)
        ui.load(start, None, outs)
    return ui


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", choices=["dev", "own"], default="dev", dest="which",
                    help="dev: the Roboflow hearts (labels/dev_team_scores.csv); own: data/own_test")
    ap.add_argument("--rater", default="A", help="A or B (the score_<rater> column)")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    rater = args.rater.upper()
    if rater not in ("A", "B"):
        ap.error("--rater must be A or B")
    path, folder = set_paths(cfg, args.which)
    try:
        sheet = Sheet(path, folder, rater)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    ui = build_ui(cfg, sheet, rater, args.which)
    ui.launch(server_name="127.0.0.1", server_port=args.port, css=CSS, head=KEYS_JS, theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    sys.exit(main())
