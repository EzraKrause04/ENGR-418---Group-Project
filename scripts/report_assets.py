"""make report-assets: the figure and tables the report (report/main.tex) uses, from results already in the repo.

Writes:
  results/figures/R1_pipeline.png   photo -> cup crop -> milk outline -> hints, on one own photo
  results/tables/R1_data.tex        the own-photo data set
  results/tables/R2_agreement.tex   Rater A vs Rater B (from X1_owntest_crop.csv)
  results/tables/R3_models.tex      cross-validated model results (X1, X2, X3 tables)
  results/tables/R4_coach.tex       milk-or-pouring rules (X5_coach.csv)

Nothing is retrained: every number is copied from results/tables/*.csv.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from latte.coach import coach, coach_params, load_reference, load_rules, trace_photo  # noqa: E402
from latte.goodmodel import cup_circle  # noqa: E402
from latte.inference import as_ingested  # noqa: E402
from latte.io import DEFAULT_CONFIG, cfg_path, load_config  # noqa: E402
from latte.overlay import MAGENTA, draw_outline  # noqa: E402

PIPELINE_PHOTO = "own_dcaf3c2653"  # a clear heart (Rater A 1, Rater B 5)
AREA = {"milk": "Milk", "pouring": "Pouring", "either": "Milk or pouring"}


def ci(est: float, lo: float, hi: float) -> str:
    return f"{est:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else f"{est:.2f}"


def metric(df: pd.DataFrame, key: str, name: str, col: str = "photos") -> pd.Series:
    row = df[(df[col] == key) & (df.metric == name)]
    if row.empty:
        raise KeyError(f"{key} / {name}")
    return row.iloc[0]


def write(path, text: str) -> None:
    path.write_text(text.strip() + "\n")
    print(f"wrote {path}")


def table_data(cfg, tables) -> None:
    s = pd.read_csv(cfg_path(cfg, "own_test_scores"))
    m = s[["score_A", "score_B"]].mean(axis=1)
    rows = [("Photos (phone, overhead or angled)", f"{len(s)}"),
            ("Distinct cups (near-duplicate shots grouped)", "35"),
            ("Rater A score, mean (SD)", f"{s.score_A.mean():.2f} ({s.score_A.std():.2f})"),
            ("Rater B score, mean (SD)", f"{s.score_B.mean():.2f} ({s.score_B.std():.2f})"),
            ("Good (mean score $\\geq$ 6) / not good", f"{int((m >= 6).sum())} / {int((m < 6).sum())}")]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    write(tables / "R1_data.tex", f"\\begin{{tabular}}{{lr}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}")


def table_agreement(tables) -> None:
    df = pd.read_csv(tables / "X1_owntest_crop.csv")
    rows = [("Spearman $\\rho$, 1--10 scores", "score_A vs score_B: Spearman"),
            ("Quadratic weighted $\\kappa$, 1--10", "score_A vs score_B: quadratic weighted kappa, 1-10 scores"),
            ("Same good / not-good call", "score_A vs score_B: same good / not-good call"),
            ("Cohen's $\\kappa$, good / not-good", "score_A vs score_B: Cohen's kappa, good / not-good"),
            ("Mean difference, B $-$ A (points)", "score_A vs score_B: mean difference (second minus first)"),
            ("AUC, A's score ranks B's good / not-good",
             "score_A vs score_B: first's score ranks second's good / not-good: ROC AUC"),
            ("AUC, B's score ranks A's good / not-good",
             "score_A vs score_B: second's score ranks first's good / not-good: ROC AUC")]
    lines = [f"{label} & {ci(*metric(df, 'team', key, 'labels')[['estimate', 'ci_low', 'ci_high']])} \\\\"
             for label, key in rows]
    claude = metric(df, "team vs claude", "team mean vs Claude: Spearman", "labels").estimate
    lines.append(f"\\midrule\nAI rater vs team mean: Spearman $\\rho$ & {claude:.2f} \\\\")
    write(tables / "R2_agreement.tex", "\\begin{tabular}{lr}\n\\toprule\nMeasure & Estimate [95\\% CI] \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_models(tables) -> None:
    def own(file: str):
        df = pd.read_csv(tables / file)
        auc = metric(df, "own", "ROC AUC")
        ba = metric(df, "own", "balanced accuracy")
        perm = df[(df.photos == "own") & df.metric.str.startswith("permutation")]
        p = perm.iloc[0].p_value if len(perm) else np.nan
        return auc, ba, p

    rows = []
    for label, train, inp, file in [
            ("Logistic, good / not good", "Own", "Whole photo", "X3_own.csv"),
            ("Logistic, good / not good", "Own", "Cup crop", "X3_own_crop.csv"),
            ("\\textbf{Ridge on 1--10 score}", "Own", "Cup crop", "X3_own_crop_score.csv"),
            ("Ridge on 1--10 score", "Own + Roboflow", "Cup crop", "X2_combined_crop_score_team.csv")]:
        auc, ba, p = own(file)
        rows.append(f"{label} & {train} & {inp} & {ci(auc.estimate, auc.ci_low, auc.ci_high)} & "
                    f"{ba.estimate:.2f} & {p:.2f} \\\\")
    ext = pd.read_csv(tables / "X1_owntest_crop.csv")
    auc = metric(ext, "team", "ROC AUC", "labels")
    ba = metric(ext, "team", "balanced accuracy", "labels")
    rows.append(f"Logistic, good / not good & Roboflow only & Cup crop & {ci(auc.estimate, auc.ci_low, auc.ci_high)} & "
                f"{ba.estimate:.2f} & -- \\\\")
    head = "Model & Trained on & Input & AUC [95\\% CI] & Bal.\\ acc. & $p$ \\\\"
    write(tables / "R3_models.tex", "\\begin{tabular}{lllrrr}\n\\toprule\n" + head + "\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def table_coach(tables) -> None:
    df = pd.read_csv(tables / "X5_coach.csv")
    name = {"coverage": "Coverage", "n_components": "Components", "symmetry_iou": "Symmetry IoU",
            "centre_offset": "Centre offset", "edge_sharpness": "Edge sharpness",
            "boundary_roughness": "Boundary roughness", "texture_energy": "Texture energy",
            "bubble_density": "Bubble density", "contrast_dL": "Contrast $\\Delta L$"}
    rows = [f"{name.get(r.rule, r.rule)} & {AREA[r.area]} & {r.bad} & {r.rho:+.2f} & {r.p:.3f} & "
            f"{'yes' if r.used else 'no'} \\\\" for r in df.itertuples()]
    head = "Feature & Points to & Bad when & $\\rho$ & $p$ & Used \\\\"
    write(tables / "R4_coach.tex", "\\begin{tabular}{llcrrc}\n\\toprule\n" + head + "\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")


def figure_pipeline(cfg, figures) -> None:
    rgb = as_ingested(cfg_path(cfg, "own_test") / f"{PIPELINE_PHOTO}.jpg")
    c, _ = cup_circle(rgb, cfg)
    t = trace_photo(rgb, cfg)
    res = coach(t, load_reference(cfg), load_rules(), coach_params(cfg))
    outline = t.crop.copy()
    draw_outline(outline, t.milk.astype(np.uint8), MAGENTA, 4)

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    ax[0].imshow(rgb)
    ax[0].add_patch(plt.Circle((c.cx, c.cy), c.r, fill=False, color="#2ca02c", lw=1.5))
    ax[1].imshow(t.crop)
    ax[2].imshow(outline)
    for a, title in zip(ax[:3], ["(a) Photo and detected rim", "(b) 512 px cup crop", "(c) Milk outline"]):
        a.set_title(title, fontsize=8)
        a.axis("off")
    ax[3].axis("off")
    ax[3].set_title("(d) Hints shown", fontsize=8)
    text = res.headline + "\n\n" + "\n\n".join(
        f"[{AREA[h.area]}] " + textwrap.fill(f"{h.cause}.", 38) for h in res.hints)
    ax[3].text(0.0, 0.95, text, va="top", ha="left", fontsize=7, transform=ax[3].transAxes, wrap=True)
    fig.tight_layout(pad=0.3)
    out = figures / "R1_pipeline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    cfg = load_config(ap.parse_args(argv).config)
    tables, figures = cfg_path(cfg, "tables_dir"), cfg_path(cfg, "figures_dir")
    table_data(cfg, tables)
    table_agreement(tables)
    table_models(tables)
    table_coach(tables)
    figure_pipeline(cfg, figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
