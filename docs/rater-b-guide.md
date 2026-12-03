# Getting started: Rater B / Pourer B (Ezra)

Everything you need to pour, photograph, label and train on your side. The full protocol is in [protocol.md](protocol.md), and the brief is [CLAUDE.md](../CLAUDE.md).

## 0. Where we are (Nov 28)

All the code is built and tested, but **there is no real data yet**. The brief's go/no-go check (30 usable cups by Nov 27) has slipped, so collection is now the critical path:

- **Target:** at least 120 cups (20 in each of the 6 cells), about 12 a day between us.
- **Data freeze:** Thu Dec 3, evening.
- Both of us label **every** cup.

## 1. One-time setup

```bash
git clone git@github.com:EzraKrause04/ENGR-418---Group-Project.git latte-coach
cd latte-coach
make setup          # Python 3.11 venv; uses uv if you have it
make test           # should end with "passed"
make weights        # once, while online: the DINOv2 model weights (about 90 MB)
```

Keep the clone in a path without `:` in it; a colon breaks the venv.

**iPhone:** go to Settings → Camera → Formats and choose **Most Compatible**, because ingest rejects HEIC.

## 2. Rules

- **Only photos we take ourselves.** No scraping from Reddit, Instagram, YouTube or anywhere else. The brief forbids it (section 2), and the repo is public.
- **No downloaded images for training, labelling or evaluation.** The one licensed set the brief allows, Roboflow "latte-art-hearts", may only be used to tune rim detection and segmentation (section 6.6). Its page says CC BY 4.0, but many of its files are iStock stock photos, which the uploader can't relicense. Import it with `make devset SRC=<the downloaded zip>`: that drops the stock photos, strips metadata and puts the rest in `data/dev_external/` (gitignored). Then run `make qa ARGS=--dev` / `make features ARGS=--dev`. It never touches training.
- **A friend pouring?** Only on our rig, with their written OK, under a guest pourer ID: `make schedule ... POURER=C ARGS=--guest`.
- **Never commit `data/raw_full/`** (the original photos). `make ingest` strips EXIF and GPS before anything goes into `data/raw/`.
- **Log your Claude Code sessions** in [ai-use-log.md](ai-use-log.md) with "At the keyboard: Rater B". You need it for your AI declaration.

## 3. Each pouring session

```bash
git pull                                            # get the latest cup log, circles and labels first
make schedule SESSION=S03 POURER=B BLOCKS=2         # pick a session ID nobody has used yet
git add data/cup_log.csv && git commit -m "Plan S03 (B)" && git push   # claim the session ID right away
```

`make schedule` prints the randomized order of 12 cups (2 blocks of 6). For each cup, in that order:

1. Mark the milk level, steam to the cup's milk condition (thin / good / thick), and mark the level again.
2. Pour, dropping in at the cup's timing: on_time is about ½ full, late about ¾ full.
3. Photograph within 30 s, overhead at about 30 cm, with no flash and AE/AF locked. Take 2 shots and keep the sharper one, named `<cup_id>.jpg` (e.g. `S03-C04.jpg`).
4. Fill in the row in `data/cup_log.csv`: `foam_gain_pct`, `seconds_to_photo`, `milk_temp_c` (optional), `usable` (`n` for blur, glare or no heart), `notes`.

After the session:

```bash
# copy the kept photos into data/raw_full/
make ingest                     # strips EXIF/GPS, resizes, checks photos against the log
make qa                         # contact sheets in results/qa/
make circles ARGS="--who B"     # http://127.0.0.1:7861 -- A = accept, or click 3+ edge points and press S
git pull
git add data/raw data/cup_log.csv data/circles.csv
git commit -m "S03: ingest and circles (B)" && git push
```

`make circles` and `make label` keep running until you press Ctrl-C. Run them in a normal terminal.

## 4. Labelling (a day or more later)

```bash
git pull
make label ARGS="--rater B"     # http://127.0.0.1:7860 -- keys 1-5, Up/Down, U = unusable, Enter = save
git add labels/rater_B.csv && git commit -m "Labels (B)" && git push
```

- Label **every** cup, including mine. The tool only shows cups you haven't labelled yet, in a blind random order.
- **Calibration:** we both label the first 30 cups, then run `make agree`. The target is a weighted κ of at least 0.6 on Overall. If it's below 0.4, we revise the rubric and relabel those 30.
- Approve the rubric anchors in [rubric.md](rubric.md) **before** you start.

## 5. Avoiding git conflicts

- `labels/rater_B.csv` is only yours, so it never conflicts.
- `data/cup_log.csv` and `data/circles.csv` are shared, so **pull before** and **push right after** every change.
- If a merge conflict does happen in a CSV, keep both sides' rows. `circles.csv` is append-only, and the last row per cup wins.

## 6. Training the model (once there's data)

Once about 30 usable cups are labelled by both of us:

```bash
git pull
make features embed     # features + DINOv2 embeddings (only new or changed cups are recomputed)
make gonogo             # go/no-go: is there signal for milk condition / drop-in?
make train              # experiments E0-E5, leave-one-session-out CV -> results/tables/
make leakcheck          # must say PASSED
make final              # fits the demo models -> models/latte_final.joblib
make figures readme     # figures F1-F8, and the README results section
make demo               # http://127.0.0.1:7863
```

`make all` runs all of these in order (except the demo).

- One of us runs it after pulling everyone's data, then commits `results/`, `features/`, `models/final.json` and `README.md`.
- `models/latte_final.joblib` is gitignored, so the other person runs `make final` locally to use the demo.
- After the data freeze (Dec 3): run `make all`, then `make repro`. That checks a clean clone reproduces everything, and takes about an hour.

## 7. Testing the Roboflow-trained model on our own photos

We trained a good / not-good classifier on the Roboflow photos (`make train-ext`; "good" = their score of at least 6 of 10). To see whether it works on real cups, we test it on our own photos, which that model never sees. (`make train-own` then trains a second model on the Roboflow photos plus our scored photos, with cross-validation; see the README.)

1. Photograph cups overhead at about 30 cm, no flash, whole cup in frame. Pour some bad hearts on purpose: the test needs both. JPEG, not HEIC.
2. Run `make owntest SRC=<folder of photos>`. Each photo is renamed `own_<hash>` (no file names or capture times are kept) and its metadata is stripped. Running it again with new photos adds them; photos already imported are skipped.
3. Run `make test-ext`. It adds a row for each photo to `labels/own_test_scores.csv` and makes score sheets in `results/qa/own/` that show each photo with its id, in the file's order.
4. Each of us scores every photo from 1 to 10 in our own column (`score_A` for Rater A, `score_B` for you), **without looking at the other column**. A photo can be left blank until scored. Check photos for anything private (screens, faces) before committing: the repo is public.
5. Run `make test-ext` again. Commit `data/own_test/`, `labels/own_test_scores.csv` and `results/`.

`make test-ext` needs the trained model (`models/external_good.joblib`, not in git). If you don't have it, run `make train-ext` first, which needs the Roboflow images (see section 2).

## 8. What Claude Code won't write

The report text and every caption, README Key findings and Limitations, the video script, and the AI declarations are ours to write (brief, section 2).
