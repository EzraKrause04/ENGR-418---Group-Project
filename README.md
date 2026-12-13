# Latte Coach

Can one ordinary phone photo of a latte tell you whether the latte art is good, and whether to work on your milk or your pouring? A small machine-learning study on our own cups, with a demo app.

ENGR 418 (Applied Machine Learning for Engineers), UBC Okanagan, team project by Ezra Krause and Cole Robulack. The report is [report/main.pdf](report/main.pdf), and the 2.5-minute video is [video/LatteCoach_video.mp4](video/LatteCoach_video.mp4).

## Objective

From one phone photo of a latte:

1. **Good or not good:** predict whether we would call the latte art good (mean of our two 1–10 scores ≥ 6), with an honest, cross-validated estimate of how well that works.
2. **Milk or pouring:** when the milk pattern can be traced reliably, name at most two *likely* causes, each tagged Milk, Pouring or either, with a practical tip.
3. **Measure the ceiling:** "looks good" has no ground truth, so we measure how much our own two judgements agree before asking how well a model can reproduce them.

We originally planned a controlled 120-cup experiment (milk texture × drop-in timing, blind 1–5 rubric labels). The tooling for it is in the repo, but that data was never collected. The results come from 55 photos of our own cups (35 distinct pours) that we both scored from 1 to 10, blind.

## How it works

| Stage | Code | What happens |
|---|---|---|
| Photos | `make owntest SRC=<folder>` → `data/own_test/` | Metadata (including GPS) stripped; each photo renamed by a hash of its pixels |
| Scoring | `make score ARGS="--set own --rater A"` (and `B`) | One photo at a time, buttons 1–10, never shows the other rater's score → `labels/own_test_scores.csv` |
| Find the cup | `latte.geometry`, `latte.goodmodel.cup_circle` | Hough candidates for the centre, innermost dark-to-light edge ring = liquid surface; a central disk when edge support < 0.3 (rim found in 54 of 55) |
| Crop | `latte.preprocess` | Radius shrunk 4%, outside masked, resized to 512 × 512 |
| Embed | `latte.embed` | Frozen DINOv2 ViT-S/14 (384 numbers), averaged over 4 rotations |
| Model | `make train-own ARGS="--own-only --crop --regress"` | Ridge regression on the 1–10 score; P(good) from a logistic fit on inner out-of-fold predictions. 5-fold CV grouped by cup × 10 repeats, inner 3-fold tuning, cluster-bootstrap CIs, permutation test shuffling whole cups |
| Milk outline | `latte.segment`, `latte.features` | k-means (k = 2) on L\*a\*b\* separates milk from crema; ten handcrafted features (coverage, pieces, roughness, edge sharpness, texture, symmetry, ...) |
| Milk-or-pouring hints | `make coach`, `src/latte/coach.yaml` | Barista-written rules, each kept only if its feature tracks our scores in the expected direction on cleanly traced photos; withheld when the outline runs along the rim |
| Demo | `make demo` | Gradio app: cup found, good / not-good lean with its CV AUC, "What to work on" card |
| Report | `make report` | Report tables and pipeline figure (`scripts/report_assets.py`), then `report/main.pdf` with tectonic |

## Setup

Requires Python 3.11. With [uv](https://docs.astral.sh/uv/) installed, `make setup` uses it, which is fast and fetches Python 3.11 if needed. Without uv it falls back to `python3.11 -m venv`.

```bash
git clone https://github.com/EzraKrause04/ENGR-418---Group-Project.git latte-coach   # team: the SSH URL
cd latte-coach
make setup
make test
make weights        # once, while online: the DINOv2 weights (about 90 MB)
```

If `python3.11` isn't on your PATH, point the fallback at it: `make setup PY311=/path/to/python3.11`.
The Makefile always calls `.venv/bin/python` directly, so you never need to activate the venv. `make help` lists the main targets.

## Usage

**Reproduce our results** (the DINOv2 weights download once, about 90 MB):

```bash
make train-own ARGS="--own-only --crop --regress"   # best model + X3 tables/figure, models/own_score_crop.joblib
make coach                                          # milk-or-pouring rules -> models/coach.json, X5 tables
make demo                                           # http://127.0.0.1:7863
make report                                         # report tables, pipeline figure, report/main.pdf
```

Other experiments: `make train-own ARGS="--own-only"` (logistic, whole photo), `ARGS="--own-only --crop"` (logistic, crop), `ARGS="--crop --regress"` (with the online photos, which you must download first; see below), and `make test-ext` (the online-only model tested on our photos).

<details>
<summary>All Makefile targets, including the tooling for the original 120-cup plan</summary>

| When | Command | What it does |
|---|---|---|
| Before pouring | `make schedule SESSION=S05 POURER=A BLOCKS=2` | Randomized cup order (blocks of 6, every cell once per block), appended to `data/cup_log.csv` |
| After pouring | copy photos to `data/raw_full/`, fill in the cup log, then `make ingest` | Strips EXIF/GPS, resizes to 1024 px, writes `data/raw/`, checks photos ↔ log, prints counts per cell |
| After ingest | `make qa`, then `make circles` | Contact sheets of every detected liquid circle (`results/qa/`), then a browser tool (http://127.0.0.1:7861) to accept or fix each one |
| After the circles | `make features`, `make embed` | Segmentation, handcrafted features (`features/features.csv`, overlays in `results/qa/`) and cached embeddings (`features/emb_*`) |
| Next day | `make label` | Blind labelling in the browser (http://127.0.0.1:7860) |
| After calibration | `make agree` | Weighted κ, Spearman ρ and mean absolute difference per rubric dimension |
| Go/no-go (≥ 30 usable cups) | `make gonogo` | Feature box plots by condition, leave-one-session-out accuracy for milk condition and drop-in, spread of Overall scores, with the brief's decision rules as hints |
| After features, embeddings and labels | `make train`, then `make leakcheck` | Experiments E0–E5 → `results/tables/` plus a run record per experiment in `results/runs/`; the leakage check must PASS |
| After `make train` | `make final` | Refits the demo models on all usable cups → `models/latte_final.joblib` (summary in `models/final.json`) |
| To show it off | `make demo` | http://127.0.0.1:7863: upload or take a photo → cup found, milk outline and symmetry axis, score ± error, top two fixes, milk diagnosis (only when reliable). Use held-out photos with `make demo ARGS="--examples a.jpg b.jpg"` |
| For the report | `make figures`, then `make readme` | Figures F1–F8 and table T1; the Results section below is filled from `results/tables/` |
| Everything | `make all` | `test env qa features embed agree gonogo train leakcheck final figures readme`. Steps without enough data yet are skipped with a message. It stops at the first failure, on purpose including a leakage-check CHECK |
| External set | `make devset SRC=<export.zip> ARGS="--replace --keep-scores --exclude-list configs/dev_exclude.txt"`, then `make train-ext` | Imports the Roboflow "latte-art-hearts" export without stock photos, then trains a good / not-good classifier on it (score of at least 6 of 10) from whole-photo DINOv2 embeddings, with repeated nested CV and a permutation test. Writes `results/tables/X1_external_*.csv`, `results/figures/X1_external.png` and `results/external_good.json`. The images are gitignored, so this isn't part of `make all` or `make repro` |
| Own test photos | `make owntest SRC=<folder of your photos>`, score them in `labels/own_test_scores.csv`, then `make test-ext` | Tests the classifier trained on the Roboflow set on the team's own photos, which that model never saw. (`make train-own` trains a separate model, `models/latte_good.joblib`, on the Roboflow photos plus the team-scored own photos and reports cross-validated results, including on the own photos alone, in `results/tables/X2_combined*.csv`.) `make owntest` strips metadata, renames each photo `own_<hash of its pixels>` and adds it to `data/own_test/`. `make test-ext` adds a row for each new photo to the scores file (1–10 per rater, `score_A` and `score_B`; good = mean score of at least 6) and makes score sheets in `results/qa/own/`. Near-identical shots of one cup count as one cup in the confidence intervals. An optional `score_claude` column holds an AI rater's scores (Claude Code's, with reasons in `labels/own_test_claude.csv`); they are reported separately as `labels = claude` and never count as the team's labels. It writes `results/tables/X1_owntest*.csv`, `results/figures/X1_owntest.png` and `results/external_owntest.json` |
| Cup crops and own-only training | `ARGS=--crop` on `make train-ext`, `make test-ext` or `make train-own`; `make train-own ARGS="--own-only --crop"` | `--crop` trains on a crop of the cup's surface (the detected rim, or a central disk when no rim is found) instead of the whole photo, so the model sees the latte art rather than the table; outputs get a `_crop` suffix. `--own-only` trains and tests (cross-validated by cup) on the team's scored photos alone, so the labels follow one definition of "good"; outputs `results/tables/X3_own*.csv` |
| Your own scores for the Roboflow photos | `make devscores`, score them (`make score`), keep `external.rf_labels: team`, then `make train-own ARGS="--crop --regress"` | Numbered score sheets (`results/qa/dev/scores/`, gitignored because they show the photos; ids only, never the set's own scores) and a shuffled scores file, `labels/dev_team_scores.csv` (ids and scores only, committed). With `rf_labels: team` (the default) the combined training uses the mean of the team's scores for every Roboflow photo instead of the set's, refuses to run while any is unscored, and its outputs and model get a `_team` suffix |
| Scoring photos one at a time | `make score` (Rater A, the Roboflow hearts); `ARGS="--rater B"`; `ARGS="--set own --rater B"` for our own photos | A page at http://127.0.0.1:7866: one photo, buttons 1–10 (keys 1–9, 0 = 10), and the rubric's dimensions as a reminder. Each click is saved straight to the scores file; it resumes at the first unscored photo and never shows anyone's scores |
| Milk-or-pouring hints in the demo | `make coach`, then `make demo` | Measures the handcrafted features on every scored own photo, keeps those where the milk outline was traced cleanly, and writes `models/coach.json` (thresholds) and `results/tables/X5_coach*.csv`. The demo's "What to work on" card then names at most two *likely* causes, each tagged Milk, Pouring or Milk or pouring, from the rules in `src/latte/coach.yaml`. Rules, not a trained model: no cups with a known cause were poured. A rule is used only if its feature tracks the team's mean score in the expected direction; no hint is given when the outline runs along the rim |
| Predicting the score | `make train-own ARGS="--own-only --crop --regress"` | Learns the team's 1–10 score (ridge regression) instead of good / not-good; P(good) comes from a logistic fit on the inner folds' predicted scores. Same folds, bootstrap and permutation test as the classifier. Outputs get a `_score` suffix (`X3_own_crop_score*.csv`, `results/own_only_crop_score.json`), and the model is `models/own_score_crop.joblib`. This is the model the demo and `make field` use (`external.good_model`) |
| Field test on new cups | `make field SRC=<folder of new photos>`, each rater scores every photo in `labels/field_test_scores.csv`, then `make field` | Tests the frozen good / not-good model (`external.good_model`: `models/own_score_crop.joblib`; `ARGS="--model NAME"` for another) on cups it has never seen. The model's SHA-256 is recorded with every prediction, and predictions are made at import, before any score exists, in `results/field/predictions.csv` (append-only; `--restart` is refused once scores exist). Photos from `data/own_test`, and photos whose whole photo or cup crop is near-identical to a training photo, are left out. Results appear only once every photo has a score from every rater in `external.field_raters` (default A and B); scores changed after that need `ARGS=--labels-changed`, which the results record. Every step is logged in `results/field/log.json`. It writes `results/tables/X4_field*.csv`, `results/figures/X4_field.png` and `results/field_test.json` |
| Demo with the good / not-good model | `make demo` | Also shows the good / not-good model's verdict (`external.good_model`), its score (a ranking, not a probability), the crop it saw and its cross-validated AUC, and warns when a photo is (nearly) one the model was trained on. `ARGS=--no-good` turns it off |
| Before submitting | `make repro` | Clones the committed HEAD into a temporary folder, runs `make setup` and `make all` there (recomputing the embeddings), and checks that every table and figure is regenerated and that each table matches this checkout. It fails if the cup log, circles or labels aren't committed. `make repro REPRO=--keep` keeps the clone |

</details>

New to the repo? Start with [docs/rater-b-guide.md](docs/rater-b-guide.md). The full pouring and photo protocol is in [docs/protocol.md](docs/protocol.md). The scoring rubric is in [docs/rubric.md](docs/rubric.md), and the feedback tips are in [src/latte/tips.yaml](src/latte/tips.yaml). Interactive apps (`make label`, `make circles`, `make demo`) keep running until Ctrl-C, so start them from a normal terminal.

## Repository layout

```
configs/default.yaml   every path, seed (42) and threshold
data/own_test/         our 55 scored photos (metadata stripped, committed)
labels/own_test_scores.csv   Rater A and Rater B 1-10 scores (+ the AI rater's, reported separately)
labels/dev_team_scores.csv   our scores for the 72 online photos (ids only, no photos)
data/raw/, data/cup_log.csv, data/circles.csv, labels/rater_<X>.csv
                       for the original 120-cup plan (not collected)
src/latte/             library code: io, geometry, preprocess, segment, features, embed, data,
                       models, evaluate, feedback, inference, plots, overlay, ...
scripts/               command-line steps, one per Makefile target
app/                   Gradio apps: labelling, circle check, demo
features/              features.csv and cached embeddings
models/                demo models (joblib, gitignored: rebuild with make train-own) and coach.json
results/               tables (CSV + LaTeX), figures, QA sheets, per-run records
report/                IEEEtran report: main.tex, refs.bib, main.pdf
video/                 the project video (LatteCoach_video.mp4)
docs/                  protocol, rubric, AI-use log
tests/                 pytest suite on synthetic photos and fake studies
```

## Data protocol and privacy

- The team's own photos (`data/own_test/`) are the only photos in this repository. Nothing is scraped from social media or video sites.
- Every photo is EXIF-stripped (including GPS) by `make owntest` (or `make ingest`) before it can be committed. `data/raw_full/` is gitignored.
- Photos from anyone outside the team need that person's written OK first.
- Online photos (`data/dev_external/`, gitignored) are never committed: they aren't the team's to republish. With the course instructor's OK (December 2026), the 72 usable Roboflow hearts were also used for training experiments (`make train-ext`, `make train-own`), which the results report separately; they did not beat training on the team's own photos. The repository holds only their ids, the team's scores for them (`labels/dev_team_scores.csv`) and how to download them (below).
- The demo runs locally (127.0.0.1). Gradio's temporary uploads are deleted once they are more than 10 minutes old (checked every 10 minutes), and when the demo stops.

### Getting the online photos

The Roboflow photos aren't in this repository. To rebuild the results that use them:

1. Sign in to [Roboflow Universe](https://universe.roboflow.com), open [latte-art-hearts](https://universe.roboflow.com/home-r23oa/latte-art-hearts) (workspace `home-r23oa`, version 1), choose **Download Dataset**, format **Folder Structure**, and download the zip. Downloading means accepting Roboflow's terms yourself.
2. Import it:
   ```bash
   make devset SRC=<path to the zip> ARGS="--replace --keep-scores --exclude-list configs/dev_exclude.txt"
   ```
   This keeps 72 of the 115 photos in `data/dev_external/latte-art-hearts/`: files named as iStock photos and those listed in `configs/dev_exclude.txt` (watermarks, paintings, illustrations, text overlays) are dropped, and metadata is stripped. Each photo keeps its original file name as its id, so the ids match `labels/dev_team_scores.csv`.
3. Train: `make train-own ARGS="--crop --regress"` uses the team's scores for these photos (`external.rf_labels: team`); set `rf_labels: set` to use the set's own scores instead.

## Results

All numbers are out-of-fold on our 55 photos (35 cups, 19 good / 36 not good); full tables in `results/tables/` and the report.

**How much do we agree?** (`results/tables/R2_agreement.tex`, 95% CIs from a bootstrap over cups)

| Measure | Estimate [95% CI] |
|---|---|
| Spearman ρ, 1–10 scores | 0.59 [0.40, 0.70] |
| Same good / not-good call | 75% [61, 87] |
| Cohen's κ, good / not good | 0.44 [0.15, 0.69] |
| Rater B − Rater A, mean | +1.1 points [0.4, 1.9] |
| One rater's score ranks the other's good / not good (AUC) | 0.78–0.83 |
| Identical scores / differing by ≥ 3 points | 5 of 55 / 18 of 55 |

**Good / not-good models** (`results/tables/R3_models.tex`; chance = AUC 0.5)

| Model | Trained on | Input | AUC [95% CI] | Bal. acc. | p |
|---|---|---|---|---|---|
| Logistic | Own | Whole photo | 0.62 [0.45, 0.77] | 0.62 | 0.15 |
| Logistic | Own | Cup crop | 0.66 [0.49, 0.82] | 0.55 | 0.30 |
| **Ridge on 1–10 score** | **Own** | **Cup crop** | **0.72 [0.56, 0.84]** | **0.70** | **0.04** |
| Ridge on 1–10 score | Own + 72 online | Cup crop | 0.65 [0.48, 0.80] | 0.55 | 0.10 |
| Logistic | Online only | Cup crop | 0.34 [0.17, 0.53] | 0.37 | – |

**Milk-or-pouring rules** (`results/tables/X5_coach.csv`): on the 20 photos whose milk outline was traced cleanly, Spearman ρ with our mean score was +0.44 for heart size (coverage), −0.50 for the number of pieces, −0.56 for outline roughness, +0.44 for edge sharpness and −0.30 for texture; those rules are used in the demo.

### Original 120-cup study (not run)

The cups for the planned milk × drop-in experiment were never poured, so `make readme` (which fills the block below from `make train`) has nothing to show.

<!-- results:start -->
_No results yet: run `make features`, `make label`, `make agree`, `make train` and `make figures`, then `make readme`._
<!-- results:end -->

## Key findings

- **"Good latte art" is a judgement, not a measurement.** Scoring the same 55 photos blind, we gave the same score to only 5 and differed by 3 or more points on 18 (Spearman ρ = 0.59). One of us also scored about a point higher on average. Any model trained on our labels learns a blend of two tastes, and can't be expected to agree with us more than we agree with each other (AUC 0.78–0.83).
- **A frozen DINOv2 embedding of the cup surface plus ridge regression on our 1–10 scores beats chance** (AUC 0.72, 95% CI 0.56–0.84, permutation p = 0.04). Predicting the score worked better than predicting yes/no, and cropping to the cup worked better than the whole photo.
- **Much of that skill is recognising a well-formed heart.** Hearts were scored good twice as often as other designs (50% vs 20%), and an earlier check among hearts alone gave only AUC ≈ 0.60.
- **Someone else's labels hurt.** A model trained on 72 online photos with their uploader's scores ranked our cups below chance (AUC 0.34), and adding them to our training lowered AUC to 0.65. A coach should learn the taste of the person it coaches.
- **Simple milk-outline measurements track quality when the outline is traced correctly** (bigger, unbroken, smooth, sharp hearts scored higher), which gives plausible milk-or-pouring hints. On about two thirds of our photos the trace caught the cup wall or saucer, so the demo withholds hints rather than guessing.

## Limitations

- **Small, uncontrolled data:** 55 photos from 35 cups, from phones at varying angles, lighting, cups and backgrounds, and a mix of designs (hearts, tulips, rosettas, free pours).
- **Optimistic estimate:** about 16 model configurations were compared on the same photos before the best was chosen, so its AUC and p-value aren't corrected for that search. Only a prospective test on new cups, with the model frozen, would give an unbiased number.
- **No written scoring rubric** for the 1–10 scale, and only two raters, so the label is a personal rather than a shared standard. Each of us may also have recognised our own cups, although scoring was blind and in random order.
- **The hints are rules, not a learned diagnosis:** no cups were poured with a known milk or pouring fault. With 20 cleanly traced photos and nine rules tested, only roughness and the number of pieces pass a 5% threshold.
- **The answer depends on the photo:** in our live test, two photos of the same cup were scored 0.75 and 0.41.

## Attribution

- **DINOv2** (Oquab et al., 2023, Meta AI), ViT-S/14 weights `timm/vit_small_patch14_dinov2.lvd142m`, loaded through [timm](https://github.com/huggingface/pytorch-image-models). Apache-2.0.
- **ResNet-50** ImageNet weights from [torchvision](https://pytorch.org/vision/), used only as a fallback if DINOv2 can't be downloaded.
- Built with [scikit-learn](https://scikit-learn.org/), [scikit-image](https://scikit-image.org/), [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/), [Gradio](https://www.gradio.app/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [matplotlib](https://matplotlib.org/). Exact versions are in `requirements.txt` and `results/env.txt`.
- **External images:** the "latte-art-hearts" dataset by a Roboflow Universe user (workspace "Home", `home-r23oa`), https://universe.roboflow.com/home-r23oa/latte-art-hearts, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We used 72 of its 115 images: 31 files named as iStock photos and 12 with stock watermarks, paintings, illustrations or text overlays were left out (`configs/dev_exclude.txt`). The images were resized and their metadata stripped, and they are not redistributed in this repository. The set's 1–10 scores are its uploader's, used as labels by `make train-ext` (and by `make train-own` with `external.rf_labels: set`); `labels/dev_team_scores.csv` holds the team's own rubric scores for the same 72 photos. The page's CC BY 4.0 licence is doubtful for some files, since the set is a re-upload of photos collected from the web (including stock previews), which is one more reason they aren't redistributed here.
- **Generative AI:** Claude Code (Anthropic) built the code, tests, figures and tables, and, at the team's request (the course allows generative AI with an individual declaration), drafted the report and this README, including Key findings and Limitations, from the team's results and decisions; the team chose what to include and takes responsibility for it. Every session is logged in [docs/ai-use-log.md](docs/ai-use-log.md). The individual AI declarations are the students' own.

## License

[MIT](LICENSE), © 2026 Ezra Krause and Cole Robulack. This covers the code, our own photos in `data/own_test/`, our labels and the results. The online Roboflow photos are not in this repository and stay under their own terms (see Attribution).
