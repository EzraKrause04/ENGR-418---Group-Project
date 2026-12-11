# Report

`main.tex` is the technical report (IEEEtran conference format, 4 pages) and `main.pdf` the built copy.

- **Status (2026-12-11):** first draft written by Claude Code at the team's request. The team reviews, edits and rewrites it before submission, and declares the AI use individually (see `docs/ai-use-log.md`).
- Tables and the pipeline figure come from `make report-assets` (`scripts/report_assets.py`), which copies numbers from `results/tables/*.csv`; nothing is retrained. The score plot is `results/figures/X3_own_crop_score_own.png` from `make train-own`.
- Build: `make report` (runs `tectonic main.tex` in this folder), or upload `report/` and `results/` side by side to Overleaf.
- References are in `refs.bib`; check every entry before submitting.
