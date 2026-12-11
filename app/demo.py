"""Latte Coach demo for the video: photo -> overlays, score +/- error, top fixes, milk diagnosis (section 12).

    make demo                        # http://127.0.0.1:7863 (after make train and make final)
    make demo ARGS="--examples a.jpg b.jpg"

Upload a photo, or use the webcam, and press Analyse. The page shows:

* the cup with the detected liquid circle (green; red, and no score, if the rim
  wasn't found reliably);
* the analysed surface with the milk outline (magenta), its centre (cyan) and
  symmetry axis (yellow);
* the score as "3.5 / 5" with its typical error "± 0.5", the top fixes
  ("Likely cause ... Try ..."), and the milk diagnosis. The diagnosis says
  "unclear" when the model isn't confident, and is left out entirely when the
  model didn't beat chance (``make final`` decides; see latte.feedback).

Without ``make final`` the page still shows the overlays and measured features
and says that no trained model exists yet. Example photos must be team-owned.
By default they are the first usable ingested cups, which the final models
were fitted on, and the page says so. Use ``--examples`` for held-out team photos.

With the good / not-good model (``external.good_model``, by default
``models/own_score_crop.joblib`` from ``make train-own ARGS="--own-only --crop --regress"``)
the page also shows that model's verdict ("Leans good" / "Leans not good"), its
score, the crop it saw, and its cross-validated AUC. A score model's predicted
1-10 score is not shown: ridge pulls predictions strongly toward the mean
(a cup scored 8 can come out near 5.5), so only its ranking is meaningful. It warns when the photo is (nearly) one the model was
trained on, because then the answer is not a test. ``--good-model NAME`` picks
another bundle in models/, ``--no-good`` turns it off.

With ``models/coach.json`` (``make coach``) the page also shows "What to work on":
whether the cup more likely needs work on the milk or on the pouring, with at most
two hints. These are rules (src/latte/coach.yaml), not a trained model: each
measured feature is compared with the team's own cleanly traced photos, and no
hint is given when the milk outline can't be trusted. ``--no-coach`` turns it off.

Privacy: the server listens on 127.0.0.1 only. Gradio keeps uploads in its
temporary folder, and this app asks it to delete them after 10 minutes. Uploads
are processed like ``make ingest`` (EXIF is applied, then dropped) and never
written into the project.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import UnidentifiedImageError  # noqa: E402

from latte.coach import CoachResult, coach, coach_params, load_reference, load_rules, trace_photo  # noqa: E402
from latte.feedback import load_bundle, score_error_text  # noqa: E402
from latte.goodmodel import GoodResult, GoodScorer, ModelUnavailable  # noqa: E402
from latte.inference import Analysis, Embedder, analyse  # noqa: E402
from latte.io import DEFAULT_CONFIG, cfg_path, cup_sort_key, load_config  # noqa: E402
from latte.labels import available_cups  # noqa: E402
from latte.overlay import MAGENTA, draw_outline  # noqa: E402

CSS = """
.lc-card { border-radius: 12px; padding: .9rem 1rem; background: var(--block-background-fill); }
.lc-score { font-size: 2.6rem; font-weight: 700; line-height: 1.1; }
.lc-score small { font-size: 1.1rem; font-weight: 400; }
.lc-sub { font-size: 0.95rem; opacity: .75; margin-top: .25rem; }
.lc-fix { margin: .35rem 0; }
.lc-milk-shown { font-weight: 600; }
.lc-muted { opacity: .7; font-size: .9rem; }
.lc-warn { font-weight: 600; }
.lc-head { font-size: 1.35rem; font-weight: 700; margin-bottom: .3rem; }
.lc-tag { display: inline-block; font-size: .78rem; font-weight: 700; letter-spacing: .03em; text-transform: uppercase;
          padding: .05rem .45rem; border-radius: 4px; margin-right: .4rem; }
.lc-tag-milk { background: #e8dccb; color: #5a3d1e; }
.lc-tag-pouring { background: #d6e4f0; color: #1f4466; }
.lc-tag-either { background: #e4e4e4; color: #444; }
h3.lc-h { margin: .2rem 0 .4rem; font-size: 1.05rem; }
footer { display: none !important; }
"""

TITLE = "Latte Coach"
SUBTITLE = "Score a latte-art heart from one photo and get the two most useful fixes."
HONESTY = ("Scores are model estimates with their typical error (±). Fixes and the milk diagnosis name "
           "<i>likely</i> causes, never certain ones; the diagnosis is only shown when the model was reliable "
           "in cross-validation.")


# What the page says about the good / not-good model. The team decides this wording (brief section 11).
GOOD_HONESTY = ("The score ranks cups; it is not a probability. In cross-validation the model mostly told hearts "
                "from other designs, and it has not been shown to judge how good a heart is.")


def render_good(res: GoodResult, scorer: GoodScorer) -> str:
    """HTML card for the good / not-good model's answer."""
    verdict = "Leans good" if res.good else "Leans not good"
    where = {"rim": "cup found from its rim", "centre": "rim not found, so the centre of the photo was used",
             "whole": "whole photo"}.get(res.how, res.how)
    out = (f"<div class='lc-score'>{verdict}</div>"
           f"<div class='lc-sub'>model score {res.p_good:.2f} (good if 0.50 or more) · {html.escape(where)}</div>")
    if res.seen is not None and res.seen.is_training(scorer.cfg):
        sim = max(res.seen.whole, res.seen.crop or 0.0)
        out += (f"<p class='lc-warn'>⚠️ This photo is (nearly) one the model was trained on "
                f"(similarity {sim:.3f} to {html.escape(res.seen.nearest_id)}), so this answer is not a test.</p>")
    elif res.seen_error:
        out += (f"<p class='lc-warn'>⚠️ Couldn't check whether this photo is one the model was trained on: "
                f"{html.escape(res.seen_error)}</p>")
    cv = scorer.cv_summary()
    if cv and cv.get("auc") is not None:
        lo, hi = cv["auc_ci"]
        out += (f"<p class='lc-muted'>Cross-validated on {cv['photos']} photos of {cv['cups']} of our cups: "
                f"ROC AUC {cv['auc']:.2f} (95% CI {lo:.2f}–{hi:.2f}); 0.5 is chance.</p>")
    else:
        out += "<p class='lc-muted'>No cross-validation results were found for this exact model.</p>"
    return out + f"<p class='lc-muted'>{html.escape(GOOD_HONESTY)}</p>"


AREA_LABEL = {"milk": "Milk", "pouring": "Pouring", "either": "Milk or pouring"}


def coach_note(ref: dict[str, Any]) -> str:
    """The honesty line under the hints, with the numbers from make coach."""
    return (f"Rule-based hints, not a trained model: each measurement is compared with {ref.get('clean_photos', '?')} "
            f"of our own photos where the heart was traced cleanly. On those photos the measurements tracked our "
            f"scores only weakly, and which ones point at the milk or the pouring is our judgement, so treat these "
            f"as <i>likely</i> causes to try, not a diagnosis.")


def render_coach(res: CoachResult, ref: dict[str, Any] | None, leans_good: bool | None = None) -> str:
    """HTML for the "What to work on" card."""
    head = res.headline
    if res.status == "ok" and not res.hints and leans_good:
        head = "Looks good: nothing stands out compared with our own cups."
    out = f"<h3 class='lc-h'>What to work on</h3><div class='lc-head'>{html.escape(head)}</div>"
    for h in res.hints:
        out += (f"<p class='lc-fix'><span class='lc-tag lc-tag-{h.area}'>{AREA_LABEL[h.area]}</span>"
                f"{html.escape(h.cause)}. <b>Try:</b> {html.escape(h.tip)}.</p>")
    if res.reason:
        out += f"<p>{html.escape(res.reason)}</p>"
    if ref and res.status == "ok":
        out += f"<p class='lc-muted'>{coach_note(ref)}</p>"
    return out


def coach_view(trace: Any) -> np.ndarray:
    """The crop the coach measured, with the traced milk outline."""
    ov = trace.crop.copy()
    draw_outline(ov, trace.milk.astype(np.uint8), MAGENTA, 3)
    return ov


def examples(cfg: dict[str, Any], given: list[str] | None, n: int = 4) -> tuple[list[str], str]:
    """(paths, label). Default: the first usable ingested cups, labelled as training cups."""
    if given is not None:
        missing = [g for g in given if not Path(g).exists()]
        if missing:
            print(f"NOTE: --examples files not found, skipped: {', '.join(missing)}")
        return [str(Path(g)) for g in given if Path(g).exists()], "Example cups (team photos)"
    raw = cfg_path(cfg, "raw")
    cups = sorted(available_cups(cfg), key=cup_sort_key)[:n]
    return [str(raw / f"{c}.jpg") for c in cups], "Example cups (team photos, used to train the model)"


def section(title: str, body: str) -> str:
    return f"<h3 class='lc-h'>{html.escape(title)}</h3>{body}" if body else ""


def render(an: Analysis) -> tuple[str, str, str, str]:
    """HTML for: score card, fixes panel, milk panel, details. Empty panels render as nothing."""
    notes = "".join(f"<p class='lc-warn'>⚠️ {html.escape(n)}</p>" for n in an.notes)
    fb = an.feedback
    fixes = milk = ""
    if an.status == "scored" and fb is not None:
        score = (f"<div class='lc-score'>{fb.score:.1f} <small>/ 5</small></div>"
                 f"<div class='lc-sub'>predicted Overall score · typical error ± {score_error_text(fb.score_error):.1f}</div>")
        body = "".join(f"<p class='lc-fix'>{i}. {html.escape(t)}</p>" for i, t in enumerate(fb.fixes_text, 1)) \
            if fb.fixes else f"<p class='lc-fix'>{html.escape(fb.fixes_text[0])}</p>"
        fixes = section("Top fixes", body)
        if fb.milk_status == "shown":
            milk = section("Milk", f"<p class='lc-milk-shown'>{html.escape(fb.milk_text)}</p>"
                           + (f"<p>{html.escape(fb.milk_tip)}</p>" if fb.milk_tip else ""))
        elif fb.milk_status == "unclear":
            milk = section("Milk", f"<p>{html.escape(fb.milk_text)}</p>")
        # withheld: the diagnosis is left out entirely (section 11.4)
    elif an.status == "no_model":
        score = ("<div class='lc-score'>–</div><div class='lc-sub'>No trained model yet: run <code>make train</code> "
                 "then <code>make final</code>. The overlays below are real.</div>")
    elif an.status == "unmeasurable" and fb is not None:
        score = f"<div class='lc-score'>–</div><div class='lc-sub'>{html.escape(fb.score_text)}</div>"
    else:  # no_rim, error
        score = "<div class='lc-score'>–</div><div class='lc-sub'>No score for this photo.</div>"
    detail = f"<p class='lc-muted'>Rim confidence {an.circle.confidence:.2f}.</p>"
    if an.status != "no_rim":  # features from a rejected crop would mean nothing
        rows = "".join(f"<tr><td>{html.escape(k)}</td><td style='text-align:right'>{v:.3f}</td></tr>"
                       for k, v in an.features.items() if np.isfinite(v))
        missing = [k for k, v in an.features.items() if not np.isfinite(v)]
        detail += (f"<table class='lc-muted'>{rows}</table>"
                   + (f"<p class='lc-muted'>Not measured: {html.escape(', '.join(missing))}</p>" if missing else ""))
    if fb is not None and fb.milk_status == "withheld" and fb.milk_reason:
        detail += f"<p class='lc-muted'>Milk diagnosis not shown: {html.escape(fb.milk_reason)}</p>"
    return notes + score, fixes, milk, detail


def build_ui(cfg: dict[str, Any], bundle: dict[str, Any] | None, example_paths: list[str],
             example_label: str = "Example cups (team photos)", embedder: Embedder | None = None,
             good: GoodScorer | None = None, coach_ref: dict[str, Any] | None = None) -> gr.Blocks:
    embedder = embedder or Embedder(cfg, bundle)
    rules, cparams = (load_rules(), coach_params(cfg)) if coach_ref is not None else (None, None)
    empty = (None, None, "", "", "", "") + ((None, "") if good is not None else ()) \
        + (("", None) if coach_ref is not None else ())

    def with_coach(outs: tuple, an: Analysis, leans_good: bool | None) -> tuple:
        if coach_ref is None:
            return outs
        try:
            trace = trace_photo(an.photo, cfg)
            return outs + (render_coach(coach(trace, coach_ref, rules, cparams), coach_ref, leans_good),
                           coach_view(trace))
        except Exception as err:
            traceback.print_exc()
            return outs + (f"<p class='lc-warn'>⚠️ The milk / pouring hints failed: {html.escape(type(err).__name__)}.</p>",
                           None)

    def run(path: str | None):
        if not path:
            gr.Warning("Upload a photo or take one with the webcam first.")
            return empty
        try:
            an = analyse(path, cfg, bundle, embedder)
        except (UnidentifiedImageError, OSError, SyntaxError) as err:  # not an image, or a truncated one
            gr.Warning(f"Couldn't read this photo ({type(err).__name__}). Try a JPEG or PNG.")
            return empty
        except Exception:  # a bug: say so plainly in the page, full traceback in the console
            traceback.print_exc()
            gr.Warning("Something went wrong analysing this photo; the details are in the terminal running make demo.")
            return empty
        score, fixes, milk, detail = render(an)
        if good is None:
            return with_coach((an.photo_overlay, an.crop_overlay, score, fixes, milk, detail), an, None)
        if bundle is None:
            score = ""  # no Overall-score model: the good / not-good card is the answer
        try:
            res = good.score(an.photo)
            return with_coach((an.photo_overlay, an.crop_overlay, score, fixes, milk, detail, res.crop,
                               render_good(res, good)), an, bool(res.good))
        except Exception as err:
            traceback.print_exc()
            msg = f"<p class='lc-warn'>⚠️ The good / not-good model failed: {html.escape(type(err).__name__)}.</p>"
            return with_coach((an.photo_overlay, an.crop_overlay, score, fixes, milk, detail, None, msg), an, None)

    with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(600, 600)) as ui:
        gr.Markdown(f"# ☕ {TITLE}\n{SUBTITLE}")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                photo = gr.Image(type="filepath", sources=["upload", "webcam"], label="Your latte (overhead photo)", height=360)
                go = gr.Button("Analyse", variant="primary", size="lg")
                if example_paths:
                    gr.Examples(example_paths, inputs=photo, label=example_label)
                gr.HTML(f"<p class='lc-muted'>{HONESTY}</p>")
            with gr.Column(scale=2):
                with gr.Row():
                    found = gr.Image(label="Cup found", interactive=False, height=300, buttons=["fullscreen"])
                    surface = gr.Image(label="Pattern analysed", interactive=False, height=300, buttons=["fullscreen"])
                if good is not None:
                    with gr.Row():
                        good_card = gr.HTML(elem_classes=["lc-card"])
                        good_crop = gr.Image(label="What the good / not-good model saw", interactive=False,
                                             height=240, buttons=["fullscreen"])
                if coach_ref is not None:
                    with gr.Row():
                        coach_card = gr.HTML(elem_classes=["lc-card"])
                        coach_img = gr.Image(label="What the hints measured (milk outline)", interactive=False,
                                             height=240, buttons=["fullscreen"])
                score = gr.HTML(elem_classes=["lc-card"])
                with gr.Row(equal_height=True):
                    fixes = gr.HTML()
                    milk = gr.HTML()
                with gr.Accordion("Details", open=False):
                    details = gr.HTML()
        outs = [found, surface, score, fixes, milk, details]
        if good is not None:
            outs += [good_crop, good_card]
        if coach_ref is not None:
            outs += [coach_card, coach_img]
        go.click(run, [photo], outs)
        photo.upload(run, [photo], outs)
    return ui


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--examples", nargs="*", help="team-owned example photos (default: the first usable ingested cups)")
    ap.add_argument("--good-model", default=None,
                    help="good / not-good bundle in models/ (default: external.good_model in the config)")
    ap.add_argument("--no-good", action="store_true", help="don't show the good / not-good model")
    ap.add_argument("--no-coach", action="store_true", help="don't show the milk / pouring hints")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    try:
        bundle = load_bundle(cfg)
        print(f"Loaded models from {cfg_path(cfg, 'models_dir')} (score: {bundle['score']['name']}, "
              f"milk: {(bundle.get('milk') or {}).get('name', 'withheld')}).")
    except FileNotFoundError as err:
        bundle = None
        print(f"NOTE: {err}. The demo will show overlays and features only.")
    embedder = Embedder(cfg, bundle)
    if embedder.needed:
        try:
            embedder.warm()
        except Exception as err:
            model = (bundle.get("embedding") or {}).get("model")
            print(f"ERROR: the score/milk models need embeddings from {model}, which can't be loaded "
                  f"({type(err).__name__}). Run `python -m latte.embed --fetch` while online.", file=sys.stderr)
            return 1
    good = None
    if not args.no_good:
        try:
            good = GoodScorer(cfg, args.good_model)
            good.warm()
            print(f"Loaded the good / not-good model {good.path.name} ({good.sha[:12]}).")
        except ModelUnavailable as err:
            print(f"NOTE: no good / not-good model: {err}")
            good = None
    coach_ref = None
    if not args.no_coach:
        try:
            coach_ref = load_reference(cfg)
            used = [k for k, v in coach_ref["rules"].items() if v.get("used")]
            print(f"Loaded the milk / pouring hints ({len(used)} rules in use, from {coach_ref['clean_photos']} photos).")
        except FileNotFoundError as err:
            print(f"NOTE: no milk / pouring hints: {err}")
    paths, label = examples(cfg, args.examples)
    ui = build_ui(cfg, bundle, paths, label, embedder, good, coach_ref)
    ui.launch(server_name="127.0.0.1", server_port=args.port, css=CSS, theme=gr.themes.Soft(), footer_links=[])
    return 0


if __name__ == "__main__":
    sys.exit(main())
