# Latte Coach -- every result in the report is produced by a target here.
#
#   make setup                      create .venv (Python 3.11) and install pinned deps
#   make schedule SESSION=S05 POURER=A BLOCKS=2
#                                   plan a randomized session, append it to data/cup_log.csv
#   make ingest                     data/raw_full -> data/raw (EXIF stripped, 1024 px)
#   make label                      open the blind labelling tool (Gradio)
#   make qa                         contact sheets of every cup circle and crop (ARGS=--dev: dev set)
#   make devset SRC=export.zip      import the licensed dev set into data/dev_external (no stock photos)
#   make train-ext                  good/not-good classifier on that set (Roboflow score >= 6; not in make all)
#   make owntest SRC=folder / make test-ext   add your own test photos / score the model on them
#   make train-own                  train on the Roboflow photos + your scored photos (cross-validated)
#   make devscores                  blind sheets to score the Roboflow photos yourselves (external.rf_labels: team)
#   make score                      score photos one at a time in the browser (ARGS="--rater B" / "--set own")
#   make field SRC=folder / make field   new cups: frozen-model predictions, then results once scored
#   make circles                    check each circle by eye: accept it or click a fix
#   make features                   segment milk vs crema, handcrafted features -> features/features.csv
#   make gonogo                     go/no-go check (section 16): box plots, LOSO accuracy, score spread
#   make weights / make embed       fetch DINOv2 weights once (online); embed every cup -> features/emb_*
#   make train / make leakcheck     experiments E0-E5 (LOSO CV) / the same on shuffled labels
#   make final / make demo          fit the demo models / open the demo (http://127.0.0.1:7863)
#   make report-assets / make report   report tables and figure / build report/main.pdf (needs tectonic)
#   make coach                      reference for the demo's milk-or-pouring hints -> models/coach.json
#   make figures / make readme      report figures F1-F8 and table T1 / fill README's Results section
#   make agree                      inter-rater agreement tables
#   make test                       run the test suite (must pass before modelling)
#   make all                        regenerate every table and figure from data/raw
#   make repro REPRO=--keep         clean clone of HEAD -> make setup -> make all -> compare tables
#
# Written for GNU Make 3.81 (the macOS default), so no 3.82+ features.
# Recipes call $(PYTHON) directly instead of `source .venv/bin/activate`:
# activate breaks when the checkout path contains a ':' (it splits $PATH).

SHELL := /bin/bash
.DEFAULT_GOAL := help

VENV := .venv
ifeq ($(OS),Windows_NT)
  PYTHON := $(VENV)/Scripts/python.exe
else
  PYTHON := $(VENV)/bin/python
endif
PY311  ?= python3.11
UV     := $(shell command -v uv 2>/dev/null)
CONFIG ?= configs/default.yaml

# One BLAS thread for result targets: multi-threaded reductions sum in
# nondeterministic order, so reruns would differ in the last bits.
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
# Gradio phones home with usage analytics unless told not to.
export GRADIO_ANALYTICS_ENABLED := False

SESSION ?=
POURER  ?=
BLOCKS  ?= 2
ARGS    ?=

.PHONY: help setup venv-check schedule ingest label circles qa features embed weights coach report report-assets \
        devset train-ext owntest test-ext train-own devscores score field agree gonogo train leakcheck final figures readme repro demo test env all clean

help:
	@sed -n '2,26p' Makefile | sed 's/^# \{0,1\}//'

# --- environment ------------------------------------------------------------

setup:
ifdef UV
	test -x $(PYTHON) || uv venv --seed --python 3.11 $(VENV)
	uv pip install --python $(PYTHON) -r requirements.txt
	uv pip install --python $(PYTHON) --no-deps -e .
else
	test -x $(PYTHON) || $(PY311) -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .
endif
	$(PYTHON) -c "import latte, numpy, pandas, sklearn, cv2, skimage, torch, timm, gradio; print('setup OK: latte', latte.__version__)"

venv-check:
	@test -x $(PYTHON) || { echo "No virtualenv at $(VENV). Run: make setup"; exit 1; }

env: venv-check
	@mkdir -p results
	$(PYTHON) -m pip freeze --exclude-editable > results/env.txt
	@echo "wrote results/env.txt"

# --- data collection and labelling -----------------------------------------

schedule: venv-check
	@test -n "$(SESSION)" -a -n "$(POURER)" || { echo "usage: make schedule SESSION=S05 POURER=A [BLOCKS=2]"; exit 1; }
	$(PYTHON) scripts/make_schedule.py --config $(CONFIG) --session $(SESSION) --pourer $(POURER) --blocks $(BLOCKS) $(ARGS)

ingest: venv-check
	$(PYTHON) scripts/ingest.py --config $(CONFIG)

label: venv-check
	$(PYTHON) app/label.py --config $(CONFIG) $(ARGS)

circles: venv-check
	$(PYTHON) app/annotate_circle.py --config $(CONFIG) $(ARGS)

agree: venv-check
	$(PYTHON) scripts/agreement.py --config $(CONFIG)

# --- image pipeline and modelling ------------------------------------------

devset: venv-check
	@test -n "$(SRC)" || { echo "usage: make devset SRC=path/to/export.zip [ARGS=--replace]"; exit 1; }
	$(PYTHON) scripts/import_dev.py --config $(CONFIG) "$(SRC)" $(ARGS)

train-ext: venv-check
	$(PYTHON) scripts/train_external.py --config $(CONFIG) $(ARGS)

owntest: venv-check
	@test -n "$(SRC)" || { echo "usage: make owntest SRC=path/to/photo-folder [ARGS=--replace]"; exit 1; }
	$(PYTHON) scripts/import_dev.py --config $(CONFIG) --own "$(SRC)" $(ARGS)

test-ext: venv-check
	$(PYTHON) scripts/train_external.py --config $(CONFIG) --test-only $(ARGS)

train-own: venv-check
	$(PYTHON) scripts/train_external.py --config $(CONFIG) --with-own $(ARGS)

devscores: venv-check
	$(PYTHON) scripts/train_external.py --config $(CONFIG) --dev-sheets

score: venv-check
	$(PYTHON) app/score.py --config $(CONFIG) $(ARGS)

field: venv-check
	$(PYTHON) scripts/field_test.py --config $(CONFIG) $(if $(SRC),--add "$(SRC)") $(ARGS)

qa: venv-check
	$(PYTHON) scripts/qa_sheets.py --config $(CONFIG) $(ARGS)

features: venv-check
	$(PYTHON) scripts/build_features.py --config $(CONFIG) $(ARGS)

embed: venv-check
	$(PYTHON) -m latte.embed --config $(CONFIG) $(ARGS)

# Download / check the embedding model weights once while online (about 90 MB for DINOv2 ViT-S/14).
weights: venv-check
	$(PYTHON) -m latte.embed --config $(CONFIG) --fetch

gonogo: venv-check
	$(PYTHON) scripts/go_no_go.py --config $(CONFIG)

train: venv-check
	$(PYTHON) scripts/train_eval.py --config $(CONFIG) $(ARGS)

# Same pipelines on labels shuffled within sessions: every model should land at chance.
leakcheck: venv-check
	$(PYTHON) scripts/train_eval.py --config $(CONFIG) --shuffle-labels

final: venv-check
	$(PYTHON) scripts/fit_final.py --config $(CONFIG)

report-assets: venv-check
	$(PYTHON) scripts/report_assets.py --config $(CONFIG)

report: report-assets
	cd report && tectonic main.tex

coach: venv-check
	$(PYTHON) scripts/fit_coach.py --config $(CONFIG)

figures: venv-check
	$(PYTHON) scripts/make_figures.py --config $(CONFIG)

readme: venv-check
	$(PYTHON) scripts/update_readme.py --config $(CONFIG)

# Reproducibility pass: clean clone of HEAD -> make setup -> make all -> compare tables with this checkout.
# make all stops at the first failing target -- including a leakage CHECK (exit 2), on purpose.
REPRO ?=
repro: venv-check
	$(PYTHON) scripts/repro_check.py $(REPRO)

demo: venv-check
	$(PYTHON) app/demo.py --config $(CONFIG) $(ARGS)

test: venv-check
	$(PYTHON) -m pytest

# Full regeneration from data/raw (data/raw_full is not in the repo, so no ingest).
# A clean clone needs `make setup` and, once while online, `make weights` (or a committed, up-to-date
# embedding cache in features/, in which case the network isn't needed). `make repro` checks all of this.
all: test env qa features embed agree gonogo train leakcheck final figures readme

clean:
	rm -rf .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
