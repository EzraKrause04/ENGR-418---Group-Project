# Generative AI use log

Evidence for each student's individual Generative AI declaration. Add an entry
at the end of every session, or after each completed build-order step.
Claude Code drafts the entry; the student at the keyboard checks it and fills in
anything it can't know (especially "Changed by hand").

## Entry template

```markdown
### YYYY-MM-DD: <build step or task>
- **At the keyboard:** Rater A / Rater B
- **Tool:** Claude Code (<model>)
- **Task:**
- **Key prompts (summary):**
- **Files created or changed:**
- **Verification:** tests run, manual review
- **Changed by hand afterwards:**
```

---

## Entries

### 2026-11-23: Build step 1, scaffold
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** create the repository layout from the brief (section 5), pinned `requirements.txt`, `pyproject.toml`, `Makefile` (all section-5 targets plus `schedule`, `label`, `circles`, `env`), `configs/default.yaml`, `.gitignore`, and placeholder modules and scripts for later build steps.
- **Key prompts (summary):** the student attached the project brief (now `CLAUDE.md`) and asked Claude Code to start the build order. Claude Code asked who was at the keyboard and for the GitHub remote. The student supplied the team repo URL, and Claude Code added it as an SSH remote, as the brief requires.
- **Files created or changed:** `CLAUDE.md`, `README.md` (stub), `Makefile`, `requirements.txt`, `pyproject.toml`, `configs/default.yaml`, `.gitignore`, `src/latte/*.py` (placeholders for steps 4–9), `scripts/*.py` and `app/*.py` placeholders, `.gitkeep` files.
- **Verification:** `rm -rf .venv && make setup` completed and imported every package. A fresh `git clone` of the commit, followed by `make setup` and `make test`, also passed.
- **Notes:** the repo lives at `~/dev/latte-coach`, with a symlink from the course folder, because the course folder's path contains `:`, which breaks `source .venv/bin/activate`. The versions are pinned to what resolved on 2026-11-23 for Python 3.11.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-23: Build step 2, collection tooling
- **At the keyboard:** as above
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** `scripts/make_schedule.py` (blocked randomization, seeded per session, pourer and first cup), `scripts/ingest.py` (EXIF/GPS strip, orientation fix, 1024 px resize, photo ↔ log validation, per-cell counts), and `docs/protocol.md`.
- **Key prompts (summary):** implement section 6 of the brief.
- **Files created or changed:** `src/latte/io.py`, `src/latte/schedule.py`, `scripts/make_schedule.py`, `scripts/ingest.py`, `docs/protocol.md`, `tests/test_schedule.py`, `tests/test_ingest.py`, `tests/conftest.py`.
- **Verification:**
  - `make test` passes.
  - Ran end-to-end on 3 synthetic phone photos carrying GPS EXIF in a scratch project. The GPS was present in the source and absent from the output, and the output was 1024 px on the longest side.
  - A strict ingest flagged the 3 planned-but-unpoured rows; `--allow-missing-photos` accepted them.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-23: Build step 3, labelling tool and agreement
- **At the keyboard:** as above
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** `app/label.py` (Gradio, blind, resumable, autosaving, keyboard-driven) and `scripts/agreement.py` (quadratic-weighted κ with bootstrap CI, Spearman ρ, mean absolute difference, calibration subset, disagreement list). Also drafted `docs/rubric.md` from the brief's anchors (pending team approval).
- **Key prompts (summary):** implement section 7 of the brief.
- **Files created or changed:** `src/latte/labels.py`, `src/latte/evaluate.py`, `app/label.py`, `scripts/agreement.py`, `docs/rubric.md`, `tests/test_labels.py`, `tests/test_agreement.py`.
- **Verification:**
  - `make test` passes (21 tests). `agreement.py` runs on fake labels.
  - Claude Code drove the labelling tool in a browser:
    - no cup ID appears in the page, and the image URL is a content hash;
    - autosave appends one row per save, and the newest row wins;
    - Previous plus a re-save corrects an earlier score, and a reload resumes at the right image;
    - a fast double Enter saves only once.
  - Browser testing found two bugs, both now fixed: each number key advanced two rows, and Gradio served the image as lossy WebP (it is now PNG).
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-24: Push to GitHub and SSH key set-up
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** get `main` onto the team repo over SSH.
- **Key prompts (summary):** the student pasted the repo URL and asked to push. Claude Code diagnosed why the push failed (GitHub rejected the key; the old 2048-bit RSA key was too short to add). It suggested a new Ed25519 key, which the student generated and added to GitHub themselves.
- **Files created or changed:** none in the repo. Four commits were pushed (`75fda71..3dac715`).
- **Verification:** `ssh -T git@github.com` authenticated; `git ls-remote` showed `main` at `3dac715`; `make test` passed before the push.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-24: Build step 4, geometry and preprocessing
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:**
  - liquid-surface circle detection (`latte.geometry`: Hough centre candidates, the innermost dark-to-light radial edge ring, a trimmed least-squares refit, and confidence = edge support);
  - the manual override and check tool (`app/annotate_circle.py`, `make circles`);
  - crop/mask/resize to 512 × 512 with a 4% radius shrink (`latte.preprocess`);
  - QA contact sheets (`scripts/qa_sheets.py`, `make qa`, `make qa ARGS=--dev`).
- **Key prompts (summary):** "Start step 4", i.e. implement sections 8.1 and 8.2 of the brief.
- **Files created or changed:**
  - `src/latte/geometry.py`, `src/latte/preprocess.py`, `src/latte/overlay.py`, `src/latte/io.py` (`load_rgb`);
  - `scripts/qa_sheets.py`, `app/annotate_circle.py`;
  - `configs/default.yaml` (geometry settings), `Makefile`, `.gitignore` (`results/qa/dev/`);
  - `docs/protocol.md` (circle check after ingest), `README.md`, `CLAUDE.md` (working notes);
  - `tests/synth.py`, `tests/test_geometry.py`, `tests/test_preprocess.py`, `tests/test_qa_and_annotate.py`.
- **Verification:**
  - `make test` passes (56 tests).
  - On synthetic photos, the detector finds the liquid edge, not the lip or the outer rim, to within 1% of r. This holds for small, large, off-centre, noisy and portrait cups, and for cups cut off by the frame edge. A photo with no cup gets confidence 0.
  - Claude Code drove the circle tool in a browser on 8 synthetic photos:
    - three clicks on the edge gave r = 122.9 px (true value 122.9) in the zoomed view, and 99.9 px (true 99.8) in the whole-photo view;
    - the A, S, C, F and arrow keys work; the list puts low-confidence photos first;
    - checked photos leave the "Not checked yet" list;
    - saving without choosing a checker is refused.
  - QA sheets were inspected visually.
  - **Not yet verified on real photos:** there are no pilot or dev images yet. Step 4 is only *done* once the students have checked the QA sheets on the pilot and dev images.
- **Deviation from the brief:** `geometry.radius_frac_min` is 0.10 rather than the brief's example of 0.20. A ~9 cm cup shot from 30 cm with a 1× lens has r ≈ 0.15 × min(H, W).
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-24: Sandbox for trying step 4
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** "How can we test it now?" Claude Code set up a gitignored sandbox project at `.cache/sandbox/` holding synthetic cup photos. The student tried `make qa` and `make circles` on it (`make … CONFIG=.cache/sandbox/configs/default.yaml`).
- **Files created or changed:** none in the repo. The sandbox lives under the gitignored `.cache/`.
- **Verification:** the student ran `make qa` on the sandbox and accepted a circle in the tool.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-25: Build step 5, segmentation and features
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:**
  - milk/crema segmentation (`latte.segment`): Otsu on L* and k-means (k = 2) on L\*a\*b\*, each followed by open/close and small-component removal;
  - the ten handcrafted features of section 8.4 (`latte.features`), each a pure function with its formula in the docstring;
  - `scripts/build_features.py` (`make features`), which writes `features/features.csv` plus QA overlays (milk outline, centroid, symmetry axis) and an Otsu vs k-means comparison sheet.
- **Key prompts (summary):** "Start step 5", i.e. implement sections 8.3–8.5 of the brief.
- **Files created or changed:**
  - `src/latte/segment.py`, `src/latte/features.py`, `src/latte/overlay.py` (outline, axis and point drawing), `src/latte/preprocess.py` (the mask now leaves out parts of the disk outside the photo);
  - `scripts/build_features.py`, `configs/default.yaml` (segment and feature settings), `Makefile`, `README.md`, `CLAUDE.md`;
  - `tests/synth.py` (`heart_crop`; hearts centred by area centroid), `tests/conftest.py`, `tests/test_features.py`, `tests/test_build_features.py`.
- **Verification:**
  - `make test` passes (94 tests). That includes the five checks section 8.5 requires: a centred heart has symmetry_iou > 0.9 and centre_offset < 0.05; shifting the heart raises centre_offset; blur lowers edge_sharpness; darker milk lowers contrast_dL; dark dots raise bubble_density.
  - Both segmentation methods recover the synthetic heart with IoU > 0.95.
  - `make features` ran on the 13-photo sandbox, and the overlays and comparison sheets were inspected.
  - Three problems turned up during checking and were fixed:
    1. bubble_density counted the milk/crema edge as bubbles, so the high-pass is now computed within each region;
    2. photo noise that the 512 px resampling enlarges was counted as bubbles, so the LoG threshold now adapts to each photo's noise;
    3. for cups cut off by the frame, the black padding counted as crema, so the mask now leaves out pixels outside the photo.
  - **Not yet verified on real photos.** Step 5 is only *done* once the students have looked at the overlays on the pilot photos and chosen `segment.method` (and checked `log_threshold`).
- **Decisions to review:**
  - boundary_roughness uses the Crofton perimeter, which gives 1.00 for a disk; skimage's default perimeter gives 1.11.
  - `symmetry_angle` is stored but kept out of the model features, because it is only the heart's orientation.
  - texture_energy is computed on the milk eroded by 2 px, so the milk/crema edge itself is left out.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-25: Build step 6, go/no-go script
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with a multi-agent review workflow
- **Task:** `scripts/go_no_go.py` (`make gonogo`), implementing section 16. It produces:
  - box plots of every feature by milk condition and by drop-in;
  - leave-one-session-out balanced accuracy of logistic regression for B1 and B2, with a within-session permutation p-value;
  - per-feature Kruskal-Wallis and Mann-Whitney tests with Holm correction;
  - a histogram of the mean Overall score;
  - decision hints that follow section 16's rules.

  Also `src/latte/data.py`, a shared loader that joins features, cup log and labels and applies the exclusions in section 10.1.
- **Key prompts (summary):** "Start step 6".
- **Files created or changed:** `src/latte/data.py`, `scripts/go_no_go.py`, `tests/test_go_no_go.py`, `configs/default.yaml` (the `gonogo` section), `Makefile`, `README.md`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes (105 tests). They run fake studies with and without planted signal, a narrow score range, too few sessions, an absent class, an all-missing feature, a broken cup log, and the exclusion rules.
  - The script ran on a fake 48-cup study: it found the planted signals (B1 0.73 against chance 0.33, p = 0.005), and the figures were inspected.
  - An independent review ran 3 reviewers with different lenses, and 2 skeptics tried to refute each finding. It confirmed 10 findings, all now fixed:
    - measured foam gain was counted as a "photo feature that separates conditions" and inflated the Holm family;
    - a cup one rater ticked unusable stayed in until the other rater labelled it;
    - chance was wrong when a class was absent;
    - the rank-biserial sign ran against the usual convention;
    - the decision hint ignored the "features separate" half of the rule;
    - a duplicated cup-log row crashed the script with an unreadable error;
    - a pandas fill warning appeared when no cup had both raters' labels.

    Unverified low-severity items were fixed as well: warning floods from all-missing features, an empty histogram, no notice about unchecked circles, and a crash in the path print.
  - **Not yet run on real data.** It needs at least 30 usable cups (Fri Nov 27).
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-25: Build step 7, embeddings
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with a multi-agent review workflow
- **Task:** `src/latte/embed.py` (`make embed`, `make weights`), implementing section 9:
  - frozen timm DINOv2 ViT-S/14 (`num_classes=0`) on the 512 px masked crop, resized to the model's input size;
  - the embedding averaged over 0/90/180/270° rotations;
  - an incremental cache in `features/emb_<model>.*`;
  - a torchvision ResNet-50 fallback used only when the download fails;
  - `load_embeddings(cfg)` for step 8.
- **Key prompts (summary):** "Start step 7".
- **Files created or changed:** `src/latte/embed.py`, `tests/test_embed.py`, `configs/default.yaml` (embed section), `requirements.txt` (torchvision pinned), `Makefile` (`weights`, ARGS for `embed`), `README.md`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes (119 tests). The embedding tests use a small, untrained network (random weights), so nothing is downloaded. They cover:
    - rotation invariance of the averaged embedding;
    - cache reuse, recompute and drop;
    - refusing a stale cache;
    - a corrupted cache;
    - the seed in the cache key;
    - a typo giving an error, not a fallback;
    - a simulated download failure falling back with a loud warning and without overwriting the main cache;
    - both models unavailable giving one clear message.
  - An independent review (2 lenses, 2 skeptics per finding) confirmed 10 problems, all fixed:
    - a fallback silently repointed step 8 to ResNet features;
    - any error, including a typo, triggered the fallback;
    - offline, the script hung for about a minute and then crashed with a raw traceback;
    - a corrupted cache crashed it, and cache files written non-atomically could get out of step;
    - random-weight embeddings were saved under the real model's name;
    - the seed was missing from the cache key;
    - the output dimension was taken from metadata instead of measured;
    - unchecked circles were not reported;
    - one test assertion could never fail.
  - **2026-11-26, after the student approved the download:**
    - `make weights` fetched `timm/vit_small_patch14_dinov2.lvd142m` (`model.safetensors`, 88 MB, from Hugging Face) into the local Hugging Face cache, outside the repo.
    - `make embed` on the 13 synthetic sandbox cups took about 11 s, and a rerun reused all 13 from the cache.
    - Sanity check (cosine similarity): the same heart photographed upright vs. sideways scored 0.999; a dull-milk variant 0.986; a bigger heart 0.886; the photo with no cup 0.677.
    - Still to come: a run on real photos.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-26: Build step 8, train/eval harness
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with multi-agent review workflows
- **Task:** implement section 10:
  - `src/latte/models.py`: pipelines and grids for the hand, emb and hand+emb feature sets, with PCA inside the pipeline;
  - nested leave-one-session-out cross-validation and metrics in `src/latte/evaluate.py`;
  - `scripts/train_eval.py` (`make train`) for experiments E0–E5, with run records and CSV + LaTeX tables;
  - a shuffled-label leakage check (`make leakcheck`).
- **Key prompts (summary):** "Start step 8".
- **Files created or changed:** `src/latte/models.py`, `src/latte/evaluate.py`, `scripts/train_eval.py`, `src/latte/embed.py` (freshness check in `load_embeddings`), `configs/default.yaml` (`train` section), `Makefile` (`train` ARGS, `leakcheck`), `tests/fake.py`, `tests/test_train_eval.py`, `tests/test_embed.py`, `README.md`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes (135 tests). The tests use fake studies, with and without planted signal; a test with a spy estimator confirms no test session is ever trained on.
  - The leakage check passes on genuinely shuffled labels, including when sessions differ in average quality, and fails on a deliberately broken shuffle.
  - On a fake 72-cup study, the planted signals are recovered. Task A: ridge_hand mean absolute error 0.45, against 0.94 for the always-guess-the-average baseline. Milk condition: logreg_hand balanced accuracy 0.90.
  - First independent review (3 lenses, 2 skeptics per finding): 12 problems confirmed, all fixed. The main ones:
    - the T3 human row compared rater-vs-rater MAE with model-vs-mean-label MAE, an unfair comparison that made the models look better than they are;
    - `latest.json` was overwritten by partial runs and stored absolute paths from this laptop;
    - stale tables survived skipped experiments;
    - metrics.json contained invalid JSON (NaN);
    - the E1 confidence intervals ignored that cups from one session are correlated;
    - per-fold and E5 macro-F1 counted absent classes as 0.

    Worthwhile unverified suggestions were also done: session-bootstrap CIs and an `above_chance` flag for Task B (step 9 needs it), the embedding model named in run records and captions, per-fold results for E3, and a run record for the leakage check.
  - A second review re-ran every original failure: all fixed. It found 4 new issues, also fixed:
    - the leakage check could flag sessions of different quality as leakage; Task A is now judged within sessions;
    - `above_chance` read "no" when it should read "unknown" with fewer than 3 sessions;
    - a skipped leakage check left its old table in place;
    - write order: tables are now written only after their run record.
  - **Not yet run on real data.**
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-27: Build step 9, feedback engine and final fit
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with multi-agent review workflows
- **Task:** implement section 11.
  - `src/latte/feedback.py`:
    - the score, rounded to 0.5, shown with a ± that describes the rounded score;
    - the top two fixes from the handcrafted Ridge contributions c_i = w_i·z_i;
    - the milk diagnosis, with a separate confidence threshold for each class, or withheld entirely.
  - `src/latte/tips.yaml`: a DRAFT copied from the brief's table, for the team to review.
  - `scripts/fit_final.py` (`make final`): refits the demo models on all usable cups.
- **Key prompts (summary):** "Start step 9".
- **Files created or changed:** `src/latte/feedback.py`, `src/latte/tips.yaml`, `scripts/fit_final.py`, `scripts/train_eval.py` (data fingerprint in run.json; `latest_run_dir` moved to `latte.evaluate`), `src/latte/evaluate.py`, `configs/default.yaml` (feedback settings), `tests/test_feedback.py`, `README.md`, `CLAUDE.md`.
- **Also this session (outside the repo):** a forwarding `Makefile` in the course folder, so `make <target>` works from there too.
- **Verification:**
  - `make test` passes (149 tests).
  - On a fake study, the engine gives sensible feedback for low- and high-scoring cups. The Ridge prediction equals intercept + Σ contributions exactly.
  - An independent review (2 lenses, 2 skeptics per finding) confirmed 10 problems, all fixed:
    - fixes could contradict the milk diagnosis ("milk too thin" next to "Likely: milk too thick"; 23 of 72 fake cups); tips now carry non-contradicting alternatives;
    - unmeasured (NaN) features were silently filled in and advised on; an empty milk mask produced a confident result;
    - "No major issues found" appeared even when a large negative contribution had no reviewed tip;
    - the same tip could fill both fix slots;
    - choosing the best of six milk models before testing it passed 2 of 8 pure-noise studies. The model is now fixed in advance (`logreg_hand`), and 0 of 8 pass;
    - `make final` reused E2/E3 results after the data changed, including when embeddings went missing; it now checks a data fingerprint;
    - a failed fit left an old bundle for the demo, and a path-printing crash occurred.

    Two worthwhile unverified suggestions were also done: per-class milk thresholds, and a ± computed for the rounded score.
  - A second review re-ran every original failure: all fixed. Its remaining notes were also fixed:
    - cleanup of the old bundle on *any* crash;
    - file permissions;
    - a fix no longer repeats the milk tip;
    - ±inf now counts as unmeasured;
    - the printed ± now matches the demo.
  - **Not yet run on real data.**
- **For the team to review:** `src/latte/tips.yaml`. Its wording comes from the brief; edit it and log the change in its changelog.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-27: Build step 10, demo app
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with multi-agent review workflows
- **Task:** implement section 12.
  - `src/latte/inference.py` takes one photo and gives overlays plus feedback, mirroring training: same ingest step, auto circle, crop, segmentation, features, embedding only when needed, then `make_feedback`.
  - `app/demo.py` (`make demo`, Gradio, http://127.0.0.1:7863) accepts an upload or webcam photo. It shows the cup found, the analysed pattern (milk outline, centroid, symmetry axis), the score as "x / 5" with its typical error, the top fixes, and the milk diagnosis, or nothing when withheld.
- **Key prompts (summary):** "Start step 10".
- **Files created or changed:** `src/latte/inference.py`, `app/demo.py`, `src/latte/io.py` (`to_8bit_rgb`, also used by ingest), `tests/test_demo.py`, `Makefile`, `README.md`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes.
  - Claude Code drove the demo in a browser on synthetic cups with models trained on a fake study: example → Analyse → overlays, score, fixes and milk panel. The numbers are meaningless with fake models.
  - An independent review (2 lenses, 2 skeptics per finding) confirmed 9 problems, all fixed:
    - when the rim wasn't found, the demo still showed a confident score, fixes and milk diagnosis. It now shows no score, because the models were trained only on checked circles;
    - a crash showed a bare "Error" and wiped the overlays; the embedding model now loads at startup, with a clear message if it can't;
    - empty "Milk" / "Top fixes" headings stayed on screen;
    - the default examples were unlabelled training cups and could include unusable ones;
    - 16-bit PNGs turned all white and were then scored; this was fixed in ingest too;
    - random-weight embeddings were not seeded;
    - already-ingested example JPEGs were compressed a second time;
    - Gradio's upload cache was never cleared;
    - the score line "5.0 ± 0.4 / 5" was easy to misread.
  - A second review re-ran every original failure: all fixed. Its small follow-ups were also done:
    - a genuine bug is no longer reported as "unreadable photo", and the traceback goes to the console;
    - Details hides the features of a rejected crop;
    - 32-bit float images are not contrast-stretched;
    - missing `--examples` files are reported.
  - `make test` passes (159 tests).
  - **Not yet run on real photos or real models.**
- **For the team:** record the video with held-out team photos (`make demo ARGS="--examples ..."`), or say on screen that the default examples were used for training.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-27: Build step 11, figures, tables and report skeleton
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with multi-agent review workflows
- **Task:**
  - `scripts/make_figures.py` (`make figures`): figures F1–F8 as 300 dpi PNGs exactly one IEEE column (3.5 in) wide, and table T1, in the reference palette (validated for colour-vision deficiency).
  - `report/`: an IEEEtran conference skeleton with section headings, float shells whose captions are left empty, and `\gentable`/`\genfig` hooks. **No report prose.**
  - `src/latte/plots.py`: the shared figure style.
- **Key prompts (summary):** "Start step 11".
- **Files created or changed:**
  - `scripts/make_figures.py`, `src/latte/plots.py`;
  - `src/latte/io.py` (generated `.tex` tables are now bare tabulars; descriptive text only in a `%` comment);
  - `report/main.tex`, `report/refs.bib`, `report/README.md`;
  - `tests/test_figures.py`, `tests/test_train_eval.py`, `Makefile`, `README.md`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes.
  - On a fake 72-cup study with synthetic photos, all 8 figures and T1 were generated and inspected visually.
  - A test checks that `report/main.tex` contains no prose: it strips every allowed construct and requires that nothing is left, and requires every caption to be empty.
  - An independent review (2 lenses, 2 skeptics per finding) confirmed 10 problems, all fixed:
    - **Academic integrity:** the generated LaTeX tables carried captions Claude had written, which would have printed in the report. Tables are now bare tabulars, and main.tex owns empty captions.
    - **F5:** the band compared model-vs-mean-label error with rater-vs-rater error, which flattered the model. The band is now a single rater's MAE against the mean label, and the title gives the like-for-like numbers.
    - **Stale figures:** run-based figures mixed old training runs with current data; they now check the data fingerprint and skip.
    - **F3:** it used whichever agreement table it found first, even a stale one; it now prefers the fresh E0 run and prints which table it used.
    - **LaTeX build:** the missing-file box broke the build on underscores, and the empty bibliography broke it too.
    - **Layout:** figures were saved at inconsistent widths, so text printed at 6–8 pt; out-of-range F5 points were dropped; a 1×1 confusion matrix was drawn when only one class existed.
    - **T1:** "photographed" counted excluded sessions.
  - A second review re-ran every original failure: all fixed. It found a few more gaps, also closed:
    - the data fingerprint covered only the averaged labels, so resolving a disagreement without changing the average went unnoticed; it now covers each rater's own labels (this also tightens `make final`);
    - `make figures` crashed when the run records existed but the features file didn't;
    - the fallback agreement table had no freshness check of its own, and `make agree` left an old table in place when there were too few cups;
    - the skeleton test didn't check the preamble;
    - a stray space at the end of every table, and a misleading message when F6 is skipped.
  - No LaTeX is installed on this laptop, so the skeleton has not been compiled. Overleaf or a local TeX install is needed.
- **For the team:** write every caption and all report text. The `%` notes at the top of each generated table describe its columns for you, and they don't print.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-27: Build step 12, README
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with a review workflow
- **Task:**
  - Rewrote `README.md`: objective, how it works, setup, usage, layout, data protocol and privacy, attribution, and License (left as a placeholder for the team).
  - Added `scripts/update_readme.py` (`make readme`, also in `make all`), which fills the Results section from `results/tables/`: numbers only.
  - **Key findings and Limitations are left as headings, with HTML comments, for the students to write.**
- **Key prompts (summary):** "Start step 12".
- **Files created or changed:** `README.md`, `scripts/update_readme.py`, `tests/test_readme.py`, `Makefile`, `CLAUDE.md`.
- **Verification:**
  - `make test` passes. The tests check that the generated block is filled from fake-study tables, that the students' sections stay untouched, and that rerunning makes no further change. A separate test checks that Key findings and Limitations contain no text.
  - An independent review checked every README claim against the code and the brief. It confirmed 8 problems, all fixed:
    - the leakage-check line could report PASS for data it never checked;
    - the Results block mixed old and new results; every item is now checked against the current data, or marked "out of date";
    - the demo's ± was quoted with different rounding from what the demo shows;
    - 2-decimal rounding hid model rankings (now 3 decimals, as in the report tables);
    - the Objective stated uncollected facts ("both raters scored every cup, blind") and an evaluative "honest";
    - the Generative-AI line didn't say Claude Code also wrote the README's descriptive sections;
    - the figure list could claim missing figures;
    - the embedding model actually used wasn't named.

    Unverified suggestions also done: the experiments list is complete (hand+emb, B3), the clone command uses HTTPS for readers, and the Gradio cache wording is exact.
- **For the team:** choose a License, and write Key findings and Limitations. The brief asks Limitations to mention that a pourer may recognize their own cups (section 7.3).
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-27/28: Build step 13, reproducibility pass
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with a review workflow
- **Task:** make sure `make all` from a clean clone (with `data/raw` present) regenerates every table and figure.
  - Added `make repro` (`scripts/repro_check.py`). It clones HEAD into a temporary folder, copies in uncommitted photos only, runs `make setup` and `make all`, checks every expected output, and compares tables with the reference.
  - `make all` now also runs the go/no-go check and the leakage check.
  - `make agree` and `make final` treat "not enough data yet" as a skip, so `make all` carries on.
  - `make embed` doesn't load the network when every embedding is cached and nothing has changed.
- **Key prompts (summary):** "Start step 13".
- **Files created or changed:** `scripts/repro_check.py`, `scripts/agreement.py`, `scripts/fit_final.py`, `src/latte/embed.py`, `Makefile`, `README.md`, `CLAUDE.md`, `tests/test_repro.py`, `tests/test_embed.py`, `tests/test_agreement.py`.
- **Verification:**
  - On a 72-cup fake study with synthetic photos, `make repro` ran a clean clone end to end in about 58 minutes on a loaded laptop. It exited 0; all 13 tables, 11 figures and the run records were regenerated; real DINOv2 embeddings were computed; the leakage check passed for all 12 models. E5 was skipped as designed (36 < 40 cups per pourer).
  - The first attempt caught a test that the embed change had broken; it was fixed.
  - Determinism: re-running features → figures in the same clone gave an identical `features.csv` and all 13 tables matched within 1e-5.
  - An independent review (2 skeptics per finding) confirmed 7 problems, all fixed:
    - the documented `make repro ARGS=--keep` passed `--keep` into the clone's own `make all` and broke it (options now go in `REPRO=`, and make variables are stripped);
    - a timeout left `make all`'s child processes running and deleted the log;
    - the check printed REPRODUCIBLE when it had compared no tables;
    - it silently copied uncommitted labels, the cup log and the embedding cache into the "clean" clone;
    - `--data` was compared against the wrong reference;
    - the embedding shortcut kept removed cups and out-of-date circle status in the cache;
    - the leakage check stopping `make all` was undocumented. It is now documented as intended.
  - `make test` passes.
- **For the team:** commit `data/raw`, `data/cup_log.csv`, `data/circles.csv` and `labels/`, then run `make repro` once before submitting.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-28: Teammate guide
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** a step-by-step guide for Rater B / Pourer B covering setup, data rules, pouring sessions, labelling, git etiquette for the shared CSVs, and training. `make label` now passes `ARGS`, so `make label ARGS="--rater B"` works.
- **Key prompts (summary):** the student asked for a write-up for the teammate, and asked whether the teammate could scrape the internet or download coffee images for training. Claude Code explained that the brief forbids scraping (section 2). Downloads are allowed only from the licensed Roboflow set, and only to develop rim detection and segmentation, never for training (section 6.6). Both rules are in the guide.
- **Files created or changed:** `docs/rater-b-guide.md`, `README.md` (link), `Makefile` (`label` takes `ARGS`).
- **Verification:** every command in the guide was checked against the Makefile and the scripts' options.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-11-28: Importer for the external dev set
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** prepare to use the Roboflow Universe "latte-art-hearts" set for developing rim detection and segmentation only (section 6.6). Added `make devset SRC=<export.zip or folder>` (`scripts/import_dev.py`).
  - It reads the export in memory (a zip is never extracted, and paths with `..` or hidden parts are skipped).
  - It drops files named as commercial stock photos (iStock, Getty, Shutterstock and others), drops names given in `--exclude-list`, and keeps one copy per original image (Roboflow's augmented copies share a name).
  - It strips all metadata and resizes like `make ingest`. It doesn't keep the set's class labels.
  - It writes `data/dev_external/latte-art-hearts/` (gitignored) with `MANIFEST.csv` (what was kept or dropped, and why) and `PROVENANCE.txt` (source, licence, credit, rules).
- **Key prompts (summary):** "sure let's do the latte-art-hearts route"; then "Use non-iStock ones". Claude Code checked the dataset page in the browser: it is listed as CC BY 4.0 with 115 images, but 16 of the first 50 file names are `istockphoto-…-612x612.jpg`. The uploader can't relicense iStock photos, so those are excluded. Claude Code recommended asking the instructor before using the rest; the students decided to use the non-stock images for pipeline development only.
- **Files created or changed:** `scripts/import_dev.py`, `tests/test_import_dev.py`, `Makefile` (`devset`; `make help` now shows only the command list), `src/latte/io.py` (`strip_and_resize` also takes an in-memory file).
- **Verification:** tests on a fake Roboflow-style export: stock and duplicate files dropped, GPS EXIF removed, a corrupt file and a `..` path skipped, the exclude list, refusing to overwrite without `--replace`, a folder instead of a zip, and `make qa ARGS=--dev` on the result. Nothing has been downloaded yet.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Roboflow set downloaded and checked
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** download the Roboflow "latte-art-hearts" export (v1, Folder Structure, 4.3 MB) and import it with `make devset`. The student signed in to Roboflow, accepted its terms and clicked the download; Claude Code ran the import and checked every image.
- **Key prompts (summary):** "lets download the roboflow one, we don't need milk condition that's redundent, we just need to train if the latte art heart is "good"". Claude Code pointed out that this changes the brief (section 6.6 says the set is never used for training) and recommended checking with Dr. Bai, relabelling with the team's rubric, and testing on the team's own cups. No training has been done yet.
- **Findings:** of 115 images, 31 are named as iStock photos and were dropped. A visual check of the other 84 found 12 more that aren't usable photos (Dreamstime, Alamy and iStock watermarks, paintings, an illustration, text overlays); they are listed in `configs/dev_exclude.txt`. 72 remain. The export was stretched to 640 × 640, and most photos are taken at an angle, so the rim detector is low-confidence on 61 of the 72.
- **Files created or changed:** `configs/dev_exclude.txt`. The images themselves stay in `data/dev_external/` (gitignored).
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Good / not-good classifier on the Roboflow set
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** the students chose to train on the Roboflow set's own scores, with "good" = a score of at least 6 of 10, and to leave out milk condition for this part. Claude Code added:
  - `make devset ... ARGS=--keep-scores`, which writes each kept image's class-folder score to `SCORES.csv`;
  - `make train-ext` (`scripts/train_external.py`, config block `external:`). It uses whole-photo DINOv2 embeddings, because rim detection fails on these angled, stretched photos. Near-duplicate photos (cosine ≥ 0.93) are kept in one fold. The model is logistic regression with C chosen in an inner stratified group k-fold, evaluated with a 5-fold outer CV repeated 10 times, a group bootstrap CI and a permutation test. The final model is saved for later use.
- **Key prompts (summary):** "Use Roboflow ≥6". Claude Code had recommended relabelling with the rubric, testing on the team's own cups and checking with Dr. Bai first; the students chose the faster option.
- **Results (72 photos, 37 good):** balanced accuracy 0.611 (95% CI 0.492–0.729), ROC AUC 0.679 (0.547–0.805), on out-of-fold predictions averaged over 10 repeats. Per repeat: balanced accuracy 0.603 (SD 0.057). Spearman between P(good) and the 1–10 score 0.41. Permutation test p = 0.0495 (100 shuffles). Two photos (heart14 and heart18) are the same image but scored 6 and 5.
- **Verification:** tests for the importer and the training script (`tests/test_train_external.py`). An independent review (3 reviewers, 1 skeptic per finding) confirmed 4 problems, all fixed:
  - the embedding cache could mix fallback (ResNet-50) and DINOv2 vectors;
  - the bootstrap CI was printed beside a different estimate;
  - the permutation test compared one repeat but was reported beside the 10-repeat mean;
  - one test didn't check that bootstrap groups stay together.
- **Files created or changed:** `scripts/train_external.py`, `scripts/import_dev.py`, `configs/default.yaml`, `Makefile`, `README.md` (usage row, attribution), `CLAUDE.md` (section 17), `tests/test_train_external.py`, `tests/test_import_dev.py`, `results/tables/X1_external_*.csv`, `results/figures/X1_external.png`, `results/external_good.json`.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Testing the classifier on the team's own photos
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** the students chose to use their own photos as a test set for the classifier trained on the Roboflow set; the photos are never used for training. Claude Code added:
  - `make owntest SRC=<folder>` (`import_dev.py --own`). It strips metadata, renames each photo `own_<hash of its pixels>` (no file names, folders or capture times are kept), adds photos without wiping the folder, and refuses Roboflow files. The committed manifest lists only the ids.
  - `make test-ext` (`train_external.py --test-only`). It keeps `labels/own_test_scores.csv` (1–10 per rater; good = mean of at least 6) and makes score sheets in `results/qa/own/`. It then scores the saved model: balanced accuracy, AUC with a bootstrap CI that treats near-identical shots of one cup as one, accuracy, Spearman and rater agreement. `make train-ext` runs this at the end.
- **Key prompts (summary):** "could I add more photos of my own?", then "As a test set", then "just uploaded all my photos of coffee latte art into the 418 file". Claude Code imported the 51 photos from the course folder's `Photos/` and pointed out that 4 of them show a laptop calendar and that many are repeated shots of the same cup. The photos and scores aren't committed yet.
- **Verification:** tests for both commands. An independent review (2 reviewers, 1 skeptic per finding) confirmed 6 problems, all fixed:
  - scores were keyed by phone file name, so they could attach to a different photo after a re-import;
  - photos with the same name from two phones were dropped as duplicates;
  - the committed manifest held original file names and folders;
  - spreadsheet edits ("8.0", blank rows, Excel encodings) broke the scores file;
  - old results stayed in place when nothing was scored;
  - the help text for `--replace` was wrong.
- **Files created or changed:** `scripts/import_dev.py`, `scripts/train_external.py`, `configs/default.yaml`, `Makefile`, `.gitignore`, `README.md`, `docs/rater-b-guide.md`, `CLAUDE.md`, `tests/test_train_external.py`, `tests/test_import_dev.py`.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Claude Code scored the own test photos as a separate AI rater
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** the student asked Claude Code to score the 51 own test photos. Claude Code declined to fill in `score_A`, because that would present an AI's judgement as the student's, and the test asks whether the model agrees with a person. With the student's agreement it added a separate `score_claude` column instead.
  - Rubric (any design, not just hearts): 9–10 near-perfect (symmetric, crisp, high contrast, centred, well-proportioned); 7–8 good with minor flaws; 5–6 recognisable with clear flaws; 3–4 poorly defined or misshapen; 1–2 almost no design. Repeated shots of one cup got the same score.
  - Scored from the score sheets, with a short reason per photo (`labels/own_test_claude.csv`). Committed (d18aa16) before any model predictions were made.
  - `make test-ext` now reports the team's labels and Claude's separately (`labels` column: `team`, `claude`, `team vs claude`), and never mixes them.
- **Key prompts (summary):** "can you score them for me", then "Yes, separate column".
- **Results against Claude's scores only (no team scores yet):** 51 photos from 32 distinct cups; 32 good and 19 not by Claude's scores. Balanced accuracy 0.706 (95% CI 0.529–0.898), ROC AUC 0.730 (0.494–0.933), accuracy 0.725 (majority class 0.627), Spearman 0.44. These measure agreement with an AI rater, not with the team.
- **Files created or changed:** `labels/own_test_scores.csv` (`score_claude`), `labels/own_test_claude.csv`, `scripts/train_external.py`, `tests/test_train_external.py`, `README.md`, `CLAUDE.md`, `results/tables/X1_owntest*.csv`, `results/figures/X1_owntest_claude.png`, `results/external_owntest.json`.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Training on the Roboflow set plus the team's own photos (make train-own)
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** the student asked to train the model on their own photos as well. Claude Code added `make train-own` (`train_external.py --with-own`).
  - It trains on the 72 Roboflow photos (labelled with the set's scores) plus the team's own photos. The own photos are labelled with the mean of `score_A` and `score_B` only, never `score_claude`.
  - Near-identical photos are grouped into cups across both sets, so one cup is never split between training and testing.
  - It reports cross-validated results for all photos, the own photos and the Roboflow photos, plus permutation tests.
  - The final model goes to `models/latte_good.joblib`. The Roboflow-only model is kept, so `make test-ext` stays a held-out test.
  - A blind scoring sheet with only the student's column (`labels/score_A_sheet.csv`, gitignored) keeps Claude's scores out of view while the student scores.
- **Key prompts (summary):** "we need to train hte model"; the student chose "Add my photos to training".
- **Verification:** a test for the combined training. An independent review (2 reviewers, 1 skeptic per finding) confirmed 2 problems, both fixed:
  - the permutation tests shuffled labels between single photos even though shots of one cup share a label, so p-values came out too small. They now shuffle whole cups. This also applies to `make train-ext`.
  - the help text and docs still said the own photos were never used for training.
- **Rerun of `make train-ext` with the corrected permutation test:** the estimates are unchanged (balanced accuracy 0.611, AUC 0.679). Permutation p = 0.0099 (0 of 100 shuffles reached the observed 0.616; null mean 0.491). The earlier run gave 0.0495, so with 100 shuffles the p-value is only resolved to roughly 0.01–0.05.
- **Files created or changed:** `scripts/train_external.py`, `scripts/import_dev.py`, `tests/test_train_external.py`, `Makefile`, `.gitignore`, `README.md`, `docs/rater-b-guide.md`, `CLAUDE.md`, `results/tables/X1_external_good.csv`, `results/external_good.json`, `results/figures/X1_external.png`, `results/external_owntest.json`.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-02: Results with Rater A's scores
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** Rater A scored the 51 own photos in a blind sheet (`labels/score_A_sheet.csv`, without Claude's column). Claude Code merged the scores into `labels/own_test_scores.csv` and committed them (0c8cf4d) before running anything. It then ran `make test-ext` and `make train-own`.
- **Held-out test (`make test-ext`, Roboflow-only model, labelled by Rater A):** 51 photos from 32 cups; 17 good and 34 not. Balanced accuracy 0.250 (95% CI 0.138–0.393), ROC AUC 0.240 (0.096–0.407), Spearman −0.35. That is below chance. Rater A vs Claude: Spearman 0.13, same good/not-good call on 47% of photos.
  - Breakdown by design (Claude's design notes): Rater A gave non-heart designs low scores (dog 1.0, swan 1.7, rosetta 2.6, tulip 2.8, against 4.3 for hearts), and the model rates almost all of them good (mean P(good) 0.88).
  - On hearts only (26 photos) the model is still inverted (AUC 0.13, Spearman −0.66). A likely cause is that whole-photo embeddings respond to the background, the cup and the framing more than to the latte art.
- **Combined training (`make train-own`, 72 Roboflow + 51 own photos):** cross-validated by cup, with no signal anywhere:
  - own photos: balanced accuracy 0.471 (CI 0.323–0.619), AUC 0.452, permutation p = 0.475;
  - all photos: balanced accuracy 0.515, AUC 0.527, p = 0.455;
  - Roboflow photos: AUC 0.541 (it was 0.679 when trained alone).
  - A likely cause is that the two label sets define "good" differently (the Roboflow scores vs Rater A's heart-only judgement).
- **Files created or changed:** `labels/own_test_scores.csv`, `results/tables/X1_owntest*.csv`, `results/tables/X2_combined*.csv`, `results/figures/X1_owntest.png`, `results/figures/X2_combined_own.png`, `results/external_owntest.json`, `results/external_combined.json`.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-03: Cup crops and own-photos-only training
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5)
- **Task:** the student chose "Yes, crop and retrain". Claude Code added two options to `scripts/train_external.py`:
  - `--crop` for every mode. The model sees a 512 px crop of the cup's surface instead of the whole photo: the automatically detected rim if its edge support is at least `external.crop_min_confidence` = 0.3, otherwise a central disk of radius 40% of the shorter side. The 0.3 cut-off was picked from a visual check of crops on both photo sets: circles down to about 0.3 framed the cup well, and near-zero ones didn't. Near-duplicate groups still come from whole-photo embeddings. Crop outputs, caches and models get a `_crop` suffix, and caches and models record a hash of the crop settings.
  - `--own-only` (with `--with-own`), which trains and tests on the team's scored photos alone, so the labels follow one definition of "good".
  - Crops: on the own photos 50 of 51 come from the rim; on the Roboflow photos 38 of 72 come from the rim and 34 are central disks.
- **Key prompts (summary):** "Yes, crop and retrain".
- **Results (labels: Roboflow scores for Roboflow photos, Rater A's scores for own photos; CIs are 95%):**
  - Roboflow only, crops, cross-validated on Roboflow: balanced accuracy 0.681 (0.568–0.788), AUC 0.720 (0.598–0.828), permutation p = 0.0099. Whole photos gave 0.611 and 0.679.
  - That model tested on the own photos (held out, Rater A's labels): AUC 0.230 (0.100–0.402), still below chance. Against Claude's scores: AUC 0.549.
  - Roboflow + own photos, crops, cross-validated by cup, on own photos: AUC 0.599 (0.393–0.787), p = 0.396.
  - Own photos only, crops: balanced accuracy 0.647 (0.486–0.790), AUC 0.696 (0.518–0.835), permutation p = 0.0594. Whole photos gave AUC 0.619, p = 0.218.
  - The results are deterministic: a rerun after the review fixes reproduced every number.
- **Verification:** tests for crop mode, own-only mode and the crop-settings guard. An independent review (1 reviewer, 1 skeptic per finding) confirmed 3 problems, all fixed:
  - the crop cache didn't record the crop settings, so changing them would have reused stale crops;
  - the whole-photo and crop embedding models weren't checked against each other;
  - the help text didn't describe the new modes.
- **Files created or changed:** `scripts/train_external.py`, `configs/default.yaml`, `tests/test_train_external.py`, `README.md`, `CLAUDE.md`, `results/tables/X1_external_*_crop.csv`, `X1_owntest_crop*.csv`, `X2_combined_crop*.csv`, `X3_own*.csv`, the matching figures and JSON records.
- **Changed by hand afterwards:** _(student to fill in)_

### 2026-12-04: How good is the model, the field test and the demo
- **At the keyboard:** Rater A
- **Tool:** Claude Code (Claude Opus 5.5), with multi-agent workflows (ultracode)
- **Key prompts (summary):** "what's next, how good is the model"; "once you're done that, let's test realworld application".
- **Model check (analysis only, nothing in the repo changed):** five parallel analyses of the own-only crop model, then a skeptic that re-ran the headline numbers. Scripts and outputs are in Claude's scratch folder, not the repo.
  - The headline numbers reproduce exactly (AUC 0.696, 95% CI 0.518–0.835; balanced accuracy 0.647), and no leakage was found.
  - Across 5 fold-seed blocks AUC is 0.66–0.71, and across 11 model variants 0.65–0.77. About 6 configurations have been scored on the same 51 photos, so a family-wise permutation p is 0.13–0.18 rather than 0.059.
  - Among heart photos only (26 photos, 17 cups) AUC is 0.595 (CI 0.35–0.83, p 0.33). A rule that ignores the image and calls every heart good gets AUC 0.647. Design-stratified AUC is 0.631. The design tags used for these splits are Claude's (`labels/own_test_claude.csv`), used only as a covariate.
  - In 4 of the 14 cups with repeat shots, near-identical shots (cosine 0.985–0.998) have opposite good / not-good labels.
  - Learning curve: the mean AUC flattens after about 16 cups; among hearts it is flat.
  - The scores are poorly calibrated (Brier 0.232 against 0.222 for a constant); a tuned cut-off did not beat 0.5 on held-out cups.
  - Audit of what is left against the brief: a checklist of student-only, shared and Claude tasks, and the places where the work now departs from the brief (sections 6.6, 6.1–6.4, 7, 10, 13, 16).
- **Code:**
  - `src/latte/goodmodel.py` (new): `GoodScorer` applies a saved good / not-good bundle to one photo through exactly the training steps, using the model's own network and never a fallback. It checks the crop settings and rotations, and checks whether a photo is a training photo, on both the whole photo and the cup crop. `ext_params`, `crop_key` and `cup_crop` moved here from `scripts/train_external.py`, which imports them.
  - `scripts/train_external.py`: `own_scores` and `score_sheets` take an optional file and folder. Each model and its JSON record now share one timestamp; the record stores the model's SHA-256, and own-trained bundles list the SHA-256 of the photos they were trained on.
  - `scripts/field_test.py` and `make field` (new): the frozen-model field test on new cups (protocol in the script's docstring and the README).
  - `app/demo.py`: a good / not-good card, the crop the model saw, the cross-validated AUC, and a warning when the photo is (nearly) a training photo. The sentence in `GOOD_HONESTY` is a placeholder for the team to reword or approve (brief section 11).
  - `scripts/import_dev.py --own` refuses the field-test folder; `configs/default.yaml` gained the field paths, `external.crop_dup_cosine` (0.97) and `external.field_raters` ([A, B]).
- **Verification:**
  - The scorer reproduces the cached training embeddings and predictions exactly on the real photos.
  - The demo was checked in the browser on two training photos: scores 0.92 and 0.03, both warned as training photos.
  - Tests: `tests/test_field_test.py` (6 tests) and the full suite.
  - `make test-ext ARGS=--crop` gives the same numbers as before.
  - An independent review (3 lenses, a skeptic per finding; the regressions lens failed on a network error, so I checked regressions by rerunning) confirmed 10 problems, all fixed:
    - zoomed or re-cropped copies of training cups passed the whole-photo check;
    - results showed once Rater A had scored, before Rater B;
    - `--restart` could redo predictions after scoring;
    - deleting a field photo dropped it silently;
    - the training-photo check could silently not run;
    - a parent folder of `data/own_test` could be imported;
    - network errors escaped as tracebacks;
    - the model and its CV record were matched by two separate timestamps;
    - HEIC files in a zip got no warning.
  - Now 19 of 20 zoomed copies of training photos are flagged. The one missed had its rim found differently, so the model saw a different crop.
- **Files created or changed:** `src/latte/goodmodel.py`, `scripts/field_test.py`, `scripts/train_external.py`, `scripts/import_dev.py`, `app/demo.py`, `configs/default.yaml`, `Makefile`, `.gitignore`, `README.md`, `tests/test_field_test.py`, this log.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-05: How could the own-photo model get better? (exploratory, nothing changed)

- **Asked:** "How do we train the model, we need to make it better."
- **Claude did:** an exploratory comparison on the same 51 photos, using the same cached DINOv2 embeddings and the same cup groups (grouped 5-fold CV, 10 repeats, labels = score_A only). The script ran from a temporary folder and is not in the repo. None of these numbers is a reported result, and they add 9 more configurations to the ones already tried on these photos.
  - Mean AUC (all photos / hearts only):
    - Logistic regression on good / not-good, as now: crop 0.69 / 0.60, whole photo 0.68 / 0.57.
    - Ridge regression on the 1–10 score: crop 0.72 / 0.66, whole photo 0.70 / 0.64, crop+whole 0.73 / 0.64.
    - 5-nearest-neighbour score: crop 0.71 / 0.67, crop+whole 0.73 / 0.70.
  - Every difference is within the noise: the SD across repeats is 0.03–0.06, and the cup bootstrap CI is about ±0.15.
  - Learning curve (ridge, crop), with training cups per fold cut to 40 / 60 / 80 / 100 %: AUC 0.66 / 0.69 / 0.69 / 0.71. It rises slowly.
  - 4 of the 14 cups with repeat shots have scores that differ by 4 or more.
- **Conclusion given to the student:** the main limits are the labels and the number of hearts, not the classifier. Suggested next steps:
  - score_B from Rater B;
  - one score per cup;
  - more heart cups in the middle of the range;
  - optionally, predict the score instead of good / not-good, chosen before testing on new cups.
- **Files created or changed:** this log.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-05: 4 new own photos imported (3 cups, taken after the Dec 3 freeze)

- **Asked:** add the new photos from Downloads to own_test.
- **Claude did:**
  - Checked the photos first: 4 iPhone photos taken 2026-12-05, with no download origin and no GPS. They show 3 cups; IMG_1457 and IMG_1458 are two shots of one cup.
  - Imported them with `make owntest`: EXIF stripped, resized and renamed to own_7e7397fe88, own_febcfcd68c (same cup), own_c7c9ed98cd and own_5bcc229e18.
  - Ran `make test-ext`. It added blank score rows and rebuilt the blind score sheet `results/qa/own/score_sheet_05.jpg` (new photos are 52–55). It did not write predictions for the unscored photos, and the predictions for the 51 scored photos are unchanged.
  - The student had also moved the original files into `data/own_test`; they still carried EXIF. Claude moved them to `data/raw_full/own_originals/` (gitignored), so only the stripped copies can be committed.
  - Claude did not score the new photos (no score_A, score_B or score_claude).
- **To disclose:** these photos were added after the Dec 3 data freeze (team decision).
- **Files created or changed:** `data/own_test/` (4 photos, MANIFEST, PROVENANCE), `labels/own_test_scores.csv` (4 blank rows), `results/qa/own/score_sheet_05.jpg`, `results/external_owntest.json`, `results/tables/X1_owntest_preds.csv` (same values), this log.
- **Changed by hand afterwards:** _(student to fill in)_
- **Scores and retraining (same day):**
  - The student scored the 4 new photos (score_A: 2, 7, 6, 6) in Numbers. Claude exported that file to CSV and checked that only those 4 cells changed, then copied it to `labels/own_test_scores.csv`.
  - Claude ran `make train-own ARGS="--own-only --crop"`: 55 photos, 35 cups (20 good, 35 not).
  - Cross-validated ROC AUC 0.676 (95% CI 0.494–0.823), balanced accuracy 0.596. The permutation p went from 0.059 to 0.188.
  - Before, on 51 photos, AUC was 0.696 and balanced accuracy 0.647. The change is within the noise.
  - `models/own_good_crop.joblib` was replaced. The field test has not started, so no predictions were tied to the old model.

## 2026-12-05 to 12-08: Online datasets, Rater B's sheet, and the score model

- **Asked:**
  - "are there more data sets on latte art on the internet";
  - a GitHub repo (justin-by/latte-art-classifier) to look at;
  - where Ezra puts his scores;
  - "lets train this thing". With no new data, the student chose, from options Claude offered, to switch to predicting the 1–10 score.
- **Online datasets (read-only; nothing downloaded):**
  - Claude ran a 7-agent search across Roboflow, Kaggle, Hugging Face, academic sources and open image collections, with a check of each find.
  - There is essentially one latte-art dataset: Kaggle "latte-art-train" (460 images: heart, rosetta, swan, tulip). It has no licence; 76 files are iStock previews and the rest look web-scraped.
  - The Roboflow sets (including latte-art-hearts, which this project used) are re-uploads of it labelled CC BY 4.0, which the uploader can't grant.
  - Wikimedia Commons has about 236 latte-art files with real per-file licences, but no quality scores.
  - Nothing found is both properly licensed and quality-scored.
  - The linked GitHub repo has no images and no licence. It is a design classifier (heart / tulip / swan / rosetta) trained on the same Kaggle set, not a quality model.
- **Rater B:** `labels/score_B_sheet.csv` (number, dev_id, blank score_B) for Ezra to fill in blind. Its numbers match the numbered photos on `results/qa/own/score_sheet_01–05.jpg`. Claude declined to fill in score_B itself or with an average of score_A and score_claude: it has to be Rater B's own judgement.
- **Code:**
  - `latte.goodmodel.ScoreModel`: standardise, then ridge regression on the 1–10 score.
    - Alpha is chosen in grouped inner folds over `grids.score_ridge_alpha` by out-of-fold squared error.
    - P(good) comes from a balanced logistic fit on the inner out-of-fold predicted scores. If that fit's slope isn't positive, P(good) is 0.5 for every photo.
  - `scripts/train_external.py --regress` (with `--with-own`): the same outer folds, repeats, bootstrap and permutation test (scores shuffled between whole cups). Outputs get a `_score` suffix, and the model is `models/own_score_crop.joblib`.
  - `external.good_model` (new; set to `own_score_crop`) picks the model the demo and `make field` use.
  - In the demo, the predicted 1–10 score is deliberately not shown. Ridge pulls it toward the mean (a cup scored 8 came out at about 5.5), so only the ranking means anything.
  - Tests: `tests/test_score_model.py` (new), the `--regress` path in `tests/test_train_external.py`, and the field-test fixture now uses the score model.
- **Result** (`make train-own ARGS="--own-only --crop --regress"`, 55 photos, 35 cups):
  - Cross-validated ROC AUC 0.730 (95% CI 0.564–0.861), balanced accuracy 0.657, permutation p = 0.030.
  - Spearman between predicted and actual score: 0.46.
  - The classifier on the same photos: AUC 0.676, p = 0.188.
  - Among the 26 heart photos (17 cups; Claude's design tags used only to split, and the 4 new untagged photos left out): 0.71, against 0.60 for the classifier.
- **Caveat for the report:** this model was chosen after the exploratory comparison (2026-12-05) showed ridge doing best, on these same photos. About 16 configurations have now been tried on them, so p = 0.03 is not corrected for that and is optimistic. The field test on new cups, with this model frozen, is the honest check.
- **Files created or changed:** `src/latte/goodmodel.py`, `scripts/train_external.py`, `scripts/field_test.py`, `app/demo.py`, `configs/default.yaml`, `README.md`, `tests/test_score_model.py`, `tests/test_train_external.py`, `tests/test_field_test.py`, `labels/score_B_sheet.csv`, `results/tables/X3_own_crop_score*.csv`, `results/own_only_crop_score.json`, `results/figures/X3_own_crop_score_own.png`, this log. `models/own_score_crop.joblib` is gitignored.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-08: Online hearts added to the score model (test)

- **Context:** the student reported that Dr. Bai said online datasets may be used to help train the models, and noted that the CLAUDE.md data rules are the team's own and can be changed. The students should record her permission (when, and how) for the report and the AI declarations.
- **Claude did:** `make train-own ARGS="--crop --regress"`. This is the score model trained on the 72 usable Roboflow latte-art-hearts photos, scored by the set's unknown rater (already local and gitignored), plus the 55 own photos.
  - Own photos: AUC 0.587 (95% CI 0.383–0.773), balanced accuracy 0.489, permutation p = 0.535, Spearman 0.28.
  - Against the own-only score model: AUC 0.730, p = 0.030.
  - Adding the online photos made the model worse on the team's cups, as both earlier combined models did. Outputs are `X2_combined_crop_score*.csv` and `results/external_combined_crop_score.json`; the model is `models/latte_score_crop.joblib`, which the demo doesn't use.
- **Not done:** the Kaggle latte-art-train folders (in the student's Downloads) were not imported.
  - They carry no quality scores, so a score model can't use them.
  - Their 115 hearts are the same photos as the Roboflow set.
  - Labelling the other designs "not good" would teach heart detection rather than heart quality.
- **Suggested:** Rater A scores the 72 usable online hearts with the team rubric, so all the labels follow one definition. Then retrain and compare.

## 2026-12-08: Score sheets for the Roboflow hearts (Rater A to score them with the rubric)

- **Asked:** make a sheet so Rater A can score the 72 usable online hearts with the team rubric (Claude's suggestion, accepted).
- **Code:**
  - `make devscores` (`train_external.py --dev-sheets`) writes:
    - `data/dev_external/latte-art-hearts/TEAM_SCORES.csv` (number, dev_id, score_A, score_B), in a fixed shuffled order (seed 42), so it doesn't follow the set's score folders;
    - 6 numbered score sheets in `results/qa/dev/scores/` that show only ids, never the set's scores.
    Both are gitignored, like the photos.
  - `external.rf_labels` (`set` by default, or `team`) chooses which scores combined training uses for the Roboflow photos. With `team` it refuses to run while any photo is unscored, and its outputs and model get a `_team` suffix.
  - Long ids on all score sheets are now shortened to 8 characters, because they overlapped.
  - Test: `test_team_scores_for_the_roboflow_photos`.
- **For blind scoring:** don't open `SCORES.csv` or `MANIFEST.csv` in that folder, because they show the set's own scores.
- **Files created or changed:** `scripts/train_external.py`, `src/latte/goodmodel.py`, `configs/default.yaml`, `Makefile`, `README.md`, `tests/test_train_external.py`, this log.

## 2026-12-08: Rater B's scores, agreement, all models retrained on both raters, and `make score`

- **Asked:** "ezra's done with his values"; "can you make it easy for me to score".
- **Rater B:** Ezra pushed `labels/score_B_sheet.csv` (commit 4c4fceb): all 55 photos, whole scores 1–10. Claude checked that the ids and order match, then copied them into `score_B` in `labels/own_test_scores.csv`. No other column changed.
- **Agreement, A vs B** (55 photos, 95% CIs resample whole cups):
  - Spearman 0.59 (0.40–0.70).
  - Same good / not-good call 0.75 (0.61–0.87); Cohen's kappa 0.44 (0.15–0.69).
  - Quadratic weighted kappa on the 1–10 scores 0.43 (0.25–0.59).
  - B scores 1.13 points higher than A on average (0.38–1.88).
  - A's score ranks B's good / not-good with AUC 0.83 (0.69–0.94); B's score ranks A's with AUC 0.78 (0.63–0.91). This is a human ceiling to compare the model with.
  - New code: `agreement_rows` in `scripts/train_external.py` gained these measures and cup-bootstrap CIs, written to `results/tables/X1_owntest*.csv`. Test: `test_agreement_rows_kappa_ceiling_and_cup_cis`.
- **Every model retrained with labels = the mean of score_A and score_B** (19 good, 36 not), as own-photo AUC (p):
  - score model, crop (the demo's and field test's): **0.718 (0.557–0.845), p 0.040**; balanced accuracy 0.702; Spearman with the mean score 0.54;
  - classifier, crop: 0.664, p 0.297;
  - classifier, whole photo: 0.618, p 0.149;
  - Roboflow + own, score model, crop: 0.602, p 0.208;
  - Roboflow + own, classifier: crop 0.539, whole 0.541;
  - Roboflow-only model tested on our photos: 0.325 (whole) / 0.338 (crop).
  - `make test-ext` removed the own score sheets (`results/qa/own/score_sheet_*.jpg`), because every photo now has both scores.
- **`make score`** (`app/score.py`, new): a scoring page at 127.0.0.1:7866.
  - It shows one photo at a time with buttons and keys for 1–10 (0 = 10), back / forward / skip, and the rubric's dimensions as a reminder.
  - Each click is written atomically to the scores file. It resumes at the first unscored photo and never shows anyone's scores.
  - Sets: `dev` (TEAM_SCORES.csv for the Roboflow hearts, the default) or `own`; `--rater A|B`.
  - Checked in the browser with a backup of TEAM_SCORES.csv: keys save and move on, and ← shows the saved score. The file was then restored byte for byte (same SHA-1).
  - Tests: `tests/test_score_app.py`.
- **Files created or changed:** `labels/own_test_scores.csv`, `scripts/train_external.py`, `app/score.py`, `Makefile`, `README.md`, `tests/test_train_external.py`, `tests/test_score_app.py`, `results/` (tables, figures, JSON records), this log.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-09: Online hearts scored by Rater A, then retrained

- **Asked:** "make it easy for me to score the 72 online hearts" (Claude opened `make score` in the browser pane), then "done scoring, retrain it".
- **Rater A's scores for the 72 Roboflow hearts** (`TEAM_SCORES.csv`, gitignored): all 72 are valid. 65 are good (score ≥ 6), against 37 by the set's own rater. Agreement with the set's scores is weak: Spearman 0.32, same good / not-good call on 56%.
- **Code / config:** `external.rf_labels: team` (the team's scores are now the default for the Roboflow photos). The fake set in the tests sets `rf_labels: set`, because it has no TEAM_SCORES.csv.
- **Results** (Roboflow + own photos, Roboflow labels = Rater A's scores, own labels = mean of A and B; cross-validated):
  - Score model, crop: own photos AUC 0.651 (95% CI 0.481–0.801), permutation p 0.099, Spearman 0.42. Over all photos AUC 0.812, but its shuffled baseline is 0.72, because the online photos are nearly all good and the own photos mostly not. That number mostly reflects which set a photo came from, so it isn't evidence of quality judgement.
  - Classifier, crop: own photos AUC 0.567, p 0.238.
  - Against the own-photo score model (the demo's): AUC 0.718, p 0.040, Spearman 0.54.
- **Conclusion given to the student:**
  - The team's own labels make the online photos hurt less than the set's labels did (0.65 against 0.60).
  - They still don't help: the own-only score model stays the best and stays the model for the demo and the field test.
  - Outputs: `X2_combined_crop_score_team*.csv`, `X2_combined_crop_team*.csv`, `results/external_combined_crop*_team.json`; the models `latte_score_team_crop.joblib` and `latte_good_team_crop.joblib` are gitignored.
- **Files created or changed:** `configs/default.yaml`, `tests/test_train_external.py`, `results/` (the `_team` tables, figures and records), this log.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-10: The online photos stay out of the repo; their ids, the team's scores and how to get them go in

- **Asked:** Ezra couldn't find the online photos. The student asked to put the 72 in the repo, then agreed to Claude's alternative and asked for it to be posted.
- **Claude did not commit the 72 Roboflow photos.** The repo is public and the photos aren't the team's to republish. Claude made a private zip (`ENGR418/latte-art-hearts-72-for-Ezra.zip`, outside the repo) for the student to send to Ezra directly.
- **Code:**
  - The team's scores for those photos moved from the gitignored `data/dev_external/latte-art-hearts/TEAM_SCORES.csv` to `labels/dev_team_scores.csv` (new `paths.dev_team_scores`; ids and scores only, committed).
  - `make devscores`, `make score` and the training all use it. `latte.goodmodel.dev_team_scores_path`.
- **README:**
  - A new "Getting the online photos" section: where to download the set, the `make devset` command that keeps the same 72, and how to train with the team's scores.
  - The data-protocol bullets now say the online photos were used for training experiments with the instructor's OK, and are never committed.
  - The attribution notes that the set's CC BY 4.0 is doubtful for some files.
- **Checked:**
  - A fresh `make devset` from the Roboflow zip, into a scratch folder, gave the same 72 photos, byte for byte, as the student's copy. The ids match `labels/dev_team_scores.csv` exactly.
  - Retraining from the moved file gave the same numbers.
- **Files created or changed:** `configs/default.yaml`, `src/latte/goodmodel.py`, `scripts/train_external.py`, `app/score.py`, `tests/test_train_external.py`, `tests/test_score_app.py`, `README.md`, `labels/dev_team_scores.csv`, this log.
- **Changed by hand afterwards:** _(student to fill in)_

## 2026-12-11: Milk-or-pouring hints in the demo (make coach)

- **At the keyboard:** Rater B
- **Tool:** Claude Code (Claude Opus 5.5)
- **Key prompts (summary):** "can you also have a way to give feedback based on its score rather better milk or better pouring technique?"; then "Yes, build it" after Claude explained that milk vs pouring can't be learned from our data (no cups with a known cause), only given as rules.
- **Exploration first:** the ten handcrafted features on all 55 scored own photos (cup crop as in the good / not-good model) showed no clear link to the mean of score_A and score_B (all |rho| <= 0.25). A contact sheet showed why: on about two thirds of the photos the milk outline caught the cup wall, the saucer or the whole surface. On the 20 photos where it didn't (outline on at most 5% of the band inside the rim), coverage, n_components, boundary_roughness, edge_sharpness and texture_energy moved with the score (|rho| 0.30-0.56). 20 photos, 4 scored good, ten features, no correction: exploratory.
- **Code:** `src/latte/coach.py` and `src/latte/coach.yaml` (rules: feature, problem direction, area milk / pouring / either, likely cause, tip; draft for the team to review), `scripts/fit_coach.py` and `make coach` (writes `models/coach.json`, `results/tables/X5_coach.csv`, `X5_coach_photos.csv`), a `coach:` block in `configs/default.yaml`, and a "What to work on" card in `app/demo.py` (`--no-coach` turns it off). A rule is used only if its feature tracks the score in the expected direction (|rho| >= 0.10); centre_offset, bubble_density and contrast_dL are not used. A hint is given when a feature is in the worst quarter of the 20 clean photos; at most two, with a headline (milk / pouring / either). No hints when the rim wasn't found, no milk was found, or the outline runs along the rim, with a retake tip instead.
- **Verification:** `tests/test_coach.py` (9 tests: untrusted traces give no hints, a small heart gives a pouring hint, blurry edges a milk hint, unused rules never show, reference directions and thresholds); the full suite passes. The demo was checked in the browser on own photos: an untrusted trace gives the retake message, and a clean one gives two pouring hints with the honesty note. On the 20 clean photos, 3 of the 4 scored good get "Nothing stands out"; this is in-sample (the thresholds come from the same photos), not a test.
- **Changed by hand afterwards:** _(student to fill in)_


## 2026-12-11: Report first draft (report/main.tex, main.pdf)

- **At the keyboard:** Rater B
- **Tool:** Claude Code (Claude Opus 5.5)
- **Decision:** Rater B pasted the course's project description and rubric, which allow generative AI with an individual declaration and reflection. The team rule in `CLAUDE.md` section 2 (Claude does not write report prose) was stricter than the course, and Rater B chose to drop it for the report: "drop it, just go based on the course and we'll do an ai decleration afterwards". `CLAUDE.md` rule 1 now says so; the individual declarations stay the students' own.
- **Scoping (Rater B's answers):** photo study framing (the 120-cup plan in one line only); results = rater agreement, the best model, the milk/pouring hints, and the AI rater as a brief side note; a 2-cup live demo in the video instead of a field test; figures = agreement table, model plot, pipeline figure; Methods = pipeline and models; 5-6 pages; built as a PDF in the repo.
- **Claude did:**
  - `scripts/report_assets.py` and `make report-assets`: `results/figures/R1_pipeline.png` and `results/tables/R1_data.tex`, `R2_agreement.tex`, `R3_models.tex`, `R4_coach.tex`, with every number copied from the existing `results/tables/*.csv`.
  - `report/main.tex`: the whole draft (abstract, all five sections, captions), and `report/refs.bib` (12 entries Claude chose: DINOv2, scikit-learn, AVA, NIMA, Food-101, Hough, Otsu, k-means, ridge, weighted kappa, Varma and Simon on CV bias, the Roboflow set). The team should check each reference.
  - Numbers checked against the tables while writing; one new figure from the data: hearts were scored good in 50% of 26 photos versus 20% of 25 other designs (design tags from `labels/own_test_claude.csv`).
  - `make report` builds `report/main.pdf` with tectonic (installed with Homebrew, with poppler to check the pages). 5 pages.
  - `tests/test_figures.py`: the test that the report held no prose is replaced by one that checks the course's sections and that every table and figure the report uses exists. `.gitignore` no longer ignores `report/*.pdf`.
- **Verification:** the PDF builds and all 5 pages were looked at; tests for figures, coach and README pass.
- **Changed by hand afterwards:** _(students to fill in)_

## 2026-12-11: Report revision (shorter, subjectivity of the scores, new example photo)

- **At the keyboard:** Rater B
- **Tool:** Claude Code (Claude Opus 5.5)
- **Key prompt (summary):** "condense some parts and talk more about the subjectivity of what our model is trying to determine ... our ratings aren't identical because we each have subjective views of what looks good. also use a different photo as an example because that wasn't a heart but more of a leaf".
- **Claude did:** rewrote `report/main.tex` (5 to 4 pages): shorter abstract, related work and methods; the subjectivity of the target in the introduction, a new results subsection "Two raters, two tastes" and the conclusion. New numbers, computed from `labels/own_test_scores.csv`: 5 of 55 photos scored identically, 15 within one point, 18 differing by 3 or more; Rater B higher on 35 photos and Rater A on 15; Rater A gave 16 scores of 1 and Rater B 2; the largest gaps (a tulip 3 vs 10, hearts 2 vs 9 and 2 vs 8); mean gap 2.7 points for middling cups against about 2.0 for clearly poor or good cups. The pipeline figure now uses a clear heart, `own_dcaf3c2653` (Rater A 1, Rater B 5), instead of the tulip-like `own_1bdbfdb46a`.
- **Check by the team:** the report says that in some big disagreements (the tulip) one rater judged against the intended heart and the other judged the pattern on its own merits. That is Claude's reading of the scores; confirm or reword it.
- **Changed by hand afterwards:** _(students to fill in)_

## 2026-12-12: Ezra's Dec 11 work pulled and checked; agreement rounding fixed

- **At the keyboard:** Rater A.
- **Asked:** "what has ezra done", then pull and check it.
- **Checked:**
  - Pulled deb2ed4 (`make coach`), bc2c173 (report draft) and 0dd10e5 (report condensed).
  - `make report` rebuilds `report/main.pdf`: 4 pages, no undefined references or citations. `make report-assets` regenerates R1–R4 byte for byte.
  - In the demo, the "What to work on" card withholds hints with a reason on both example photos: the outline runs along the rim on one, and the rim isn't found on the other.
  - On cleanly traced photos (`results/tables/X5_coach_photos.csv`, 20 of 55) it gives two hints. Cups scored well get them too: it names the weakest areas, not "looks good".
- **Bug fixed** (Claude's, from 2026-12-08): `agreement_rows` rounded a mean of two raters to whole numbers before every measure, not only weighted kappa. That moved "AI rater vs team mean: Spearman" from 0.174 to 0.18; the A vs B numbers (whole scores) are unchanged. Now only weighted kappa rounds. `X1_owntest*.csv` and `R2_agreement.tex` were regenerated and the PDF rebuilt.
  - **For the team:** the report text still says ρ = 0.18 in its results section. The generated table now says 0.17.
- **Flagged for the team:** the draft says the model's skill "mostly reflects separating hearts from other designs" and cites AUC 0.60 among hearts. That was the old classifier with score_A only. The current score model with the mean of A and B gets AUC 0.669 among the 26 heart photos (17 cups; Claude's design tags used only to split; the 4 untagged new photos left out), against 0.718 overall.
- **Files created or changed:** `scripts/train_external.py`, `tests/test_train_external.py`, `results/tables/X1_owntest*.csv`, `results/external_owntest*.json`, `results/tables/R2_agreement.tex`, `report/main.pdf`, this log.

## 2026-12-13: README rewrite, report fix, video script and assets

- **At the keyboard:** Rater B
- **Tool:** Claude Code (Claude Opus 5.5)
- **Key prompts (summary):** "fix the readme" (Claude had pointed out that the Objective still described the original 120-cup plan); "create a script for us to record our audio and then loop in visuals from our training, github repo and other things"; "write the script for us that separates into two people talking and provide the recorder and text just like my CMPE 401 project".
- **README (Claude drafted):** new tagline, Objective and How it works describing the photo study we actually ran (the 120-cup plan in one paragraph); a "Reproduce our results" block in Usage, with the old full target table folded under a `<details>`; Repository layout updated; a static Results section with the agreement, models and coach-rule tables (numbers copied from `results/tables/R2_agreement.tex`, `R3_models.tex`, `X5_coach.csv`) above the generated block; **Key findings and Limitations drafted by Claude** at Rater B's request (same decision as for the report); the Generative AI attribution line updated. `tests/test_readme.py` now checks those sections aren't empty instead of empty; `CLAUDE.md` working note updated. License still left for the team.
- **Report:** the AI-rater sentence said rho = 0.18; Rater A's fix of 2026-12-12 made it 0.17. Text changed, PDF rebuilt.
- **Video (outside the repo, in Rater B's session folder):** retrained `models/own_score_crop.joblib` with `make train-own ARGS="--own-only --crop --regress"` (reproduced AUC 0.718, p = 0.040; regenerated result files not committed). Scored the two live-test photos of the glass cup: 0.75 (good, hints withheld: outline along the rim) and 0.41 (not good, "heart is small: likely dropped in late"). Claude wrote a two-speaker script (16 sections), a narration recorder and a build script modelled on Rater B's CMPE 401 video, 13 slides from the repo's data and results, muted and trimmed clips, and a GitHub scroll from a headless-Chrome screenshot.
- **Verification:** `tests/test_readme.py` and `tests/test_figures.py` pass; the report builds; the video build was run with silent placeholders (2:57) and with a test narration file to check the audio path.
- **Changed by hand afterwards:** _(students to fill in)_

## 2026-12-13: MIT license, draft labels removed

- **At the keyboard:** Rater B
- **Tool:** Claude Code (Claude Opus 5.5)
- **Key prompt (summary):** Claude listed what was still open before submission (license, "draft" notes, this log's "changed by hand" lines, checking references); Rater B chose "Yes, MIT license" to add a license and clear the draft notes.
- **Claude did:** added `LICENSE` (MIT, Ezra Krause and Cole Robulack) and the README License section (covers code, own photos, labels and results; the Roboflow photos aren't in the repo). Removed the draft labels from `report/README.md`, the `report/main.tex` header comment (comments only; the PDF is unchanged), `src/latte/coach.yaml` (changelog line added) and the README's coach row; reworded the README's Generative AI line so it doesn't claim the team edited the text.
- **Verification:** full test suite on a fresh clone of the previous commit (219 passed), plus `tests/test_readme.py` and `tests/test_coach.py` after this change.
- **Still for the students:** the "Changed by hand afterwards" lines in this log, checking `report/refs.bib`, the video and the individual AI declarations on Canvas.
