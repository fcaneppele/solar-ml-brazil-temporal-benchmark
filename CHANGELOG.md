# Changelog

## v1.1.0 (2026-12)

Models, input data, result tables and conclusions are unchanged from v1.0.0. Every result table
was regenerated in a clean environment and is identical, cell by cell, to v1.0.0.

### Added
- `src/06_paper_statistics.py` (extended): computes every number quoted in the text, tables and captions
  of the paper, including Table I and the site description, the Spearman statistics, the design constants,
  variance compression, the darkest-decile error, the per-algorithm bias check and the grouped-importance
  shares. New output `results/tables/paper_numbers.csv`.
- `src/07_selected_summary.py`: generates `results/tables/selected_summary.csv` (Table IV), previously
  distributed without its script.
- `src/00_download_power_data.py` (replaces `src/00_download_power.py`): same request, plus `--outdir`,
  `--check` (compares a new download with `data/raw/`) and a retrieval log with the POWER API version.
- `requirements-lock.txt` with the exact versions of the verification run; `results/LICENSE` (CC BY 4.0);
  `CHANGELOG.md`.

### Changed
- Fig. 3 (`src/04_make_workflow_figure.py`): drawn at the printed width (6.85 in) and saved at 600 dpi
  (4110 px wide); line breaks revised so that no text crosses a box border (checked by the script).
  Same content.
- Fig. 7 (`src/02_make_result_figures.py`): site labels repositioned to remove overlaps; the Pearson
  annotation of the right panel moved to the upper-left corner. Same data.
- Figs. 6 and S2 (`results/figures/`): replaced by the files printed in the paper, drawn from the
  full-precision daily predictions; the v1.0.0 files were drawn from the 5-decimal CSV and differed
  only by sub-pixel antialiasing of the series lines. Same data.
- `src/01_run_pipeline.py`: `daily_predictions.csv.gz` is written with a fixed gzip timestamp, so the
  file is byte-identical across runs. Values unchanged.
- README: corrected the reproducibility statement (the pipeline is deterministic), the DOI badge and the
  figure correspondence; authors and affiliations updated.
- `CITATION.cff`, `.zenodo.json`, `LICENSE`: eight authors (A. Dal Pai removed), current affiliations,
  CNPq funding statement.

### Removed
- `legacy/S2_pipeline_v1_colab.ipynb` (first version of the pipeline, not used in the paper; still
  available in v1.0.0).

## v1.0.0 (2026-10-22)

Initial release accompanying the submission to IEEE Access.
