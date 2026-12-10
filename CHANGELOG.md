# Changelog

## v1.1.2 (2026-12-09)

Figures and one column header only. Models, input data, result tables and every plotted value are unchanged
from v1.1.1 (all result tables compared cell by cell; the supplementary workbook differs in one header cell).
Changes made in the S2 manuscript revisions R5 and R6 (2026-12-09).

### Changed
- `src/02_make_result_figures.py`:
  - F1 legend/label "F1: + astronomical" → "F1: + astronomical + DTR" (Figs. 4, 5 and S1).
  - Fig. 5 is saved with the dpi that keeps it at ≥ 600 dpi at the printed width of 6.85 in.
  - Fig. 7: all text ≥ 6 pt at print size. Cities are labeled with 3-letter codes (key in the caption). Labels are placed by a deterministic search that is checked before saving: no overlap with other labels, markers, the fitted line, the zero lines, the Pearson annotation or the frame. Leader lines are added where needed. The minus sign is now typographic. Data, axes, limits and width are unchanged.
- `src/04_make_workflow_figure.py` (Fig. 3):
  - Title "NASA POWER".
  - Predictor-set box lists the DTR in F1 and labels F2 as the upper-bound scenario.
  - The training box gives n = 1461 days.
  - "Variance decomposition (η²)" added to the evaluation box.
  - "RMSE_ref" subscript.
  - All text ≥ 6 pt at print size.
- `src/02_make_result_figures.py` (consolidation of the R5 review, 2026-12-09), for grayscale printing and color-vision deficiency. Same data, layout and pixel size, saved at ≥ 600 dpi as before.
  - Figs. 4 and S1: the red frame around the model selected ex ante gets a white outline (path effect). Frame position and line width are unchanged.
  - Fig. 5: non-significant bars (DM, Holm 5%) get a dark-gray hatch and a thin outline instead of white; the fill keeps its 0.55 transparency. The legend patch is changed the same way.
- `src/02_make_result_figures.py` (R6, 2026-12-09): Figs. 4 and S1 cell numbers enlarged from 5.2 to 6.05 pt
  (≥ 6 pt at the printed width of 6.85 in). Layout, colors, frames and pixel size (4128 × 1758) are unchanged; the
  script now checks before saving that every number fits inside its cell, clear of the frame outline. The single
  negative value (Cuiabá, F0, SVR, 2024: -0.01) keeps the hyphen-minus, because the wider typographic minus does
  not fit inside the frame at this size.
- `src/05_make_supplementary.py` (R6): the site column of sheet `S5_spearman_train` is headed "City" (was
  "Unnamed: 0"). No value changes.

## v1.1.1 (2026-12)

Models, input data and result tables are unchanged from v1.1.0. Only Fig. 1 changes (labels).

### Corrected
- v1.1.0 entry below: the fixed gzip timestamp makes the gzip header stable, but it does not make
  `daily_predictions.csv.gz` byte-identical across runs. Six random-forest values in the 5-decimal CSV
  differed by one unit in the fifth decimal (0.00001 kWh m-2 day-1) between independent runs (rounding of
  values whose full-precision difference is below 1e-14). All other result tables are identical cell by cell.
  README and the comment in `src/01_run_pipeline.py` corrected accordingly.

### Changed
- Fig. 1 (`src/03_make_map.py`): Köppen labels set to the class of the Alvares et al. (2013) raster at
  each site coordinate (Manaus Af, Brasília Cwa, Belo Horizonte Cwb, Rio de Janeiro Am, São Paulo Cfb).
  Natural Earth boundaries downloaded from a pinned commit (same files as before; Fig. 1 otherwise unchanged).
- `src/06_paper_statistics.py`: 16 new quantities quoted in the revised manuscript (η² restricted to F0–F1,
  Recife F0 rank and Diebold–Mariano p-values, number of sites where the F1 bias exceeds the F0 bias in 2025,
  HLN horizon, days in the first CV fold, number of site-years with a large squared-bias share). The 898
  quantities of v1.1.0 are unchanged; `paper_statistics.txt` is unchanged.
- `src/00_download_power_data.py`: `--check` now requires identical dates and columns, reports missing
  values and exits with status 1 if anything differs.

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
  file is byte-identical across runs. Values unchanged. *(Inaccurate; see the correction under
  v1.1.1.)*
- README: corrected the reproducibility statement (the pipeline is deterministic), the DOI badge and the
  figure correspondence; authors and affiliations updated.
- `CITATION.cff`, `.zenodo.json`, `LICENSE`: eight authors (A. Dal Pai removed), current affiliations,
  CNPq funding statement.

### Removed
- `legacy/S2_pipeline_v1_colab.ipynb` (first version of the pipeline, not used in the paper; still
  available in v1.0.0).

## v1.0.0 (2026-10-22)

Initial release accompanying the submission to IEEE Access.
