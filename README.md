# Predictor information content vs. algorithm choice in ML estimation of daily solar energy — Brazil, 10 cities

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23710564.svg)](https://doi.org/10.5281/zenodo.23710564)

Code, data and results accompanying the manuscript

> F. de L. Caneppele, C. P. Tieghi, C. E. C. Nogueira, J. A. C. Siqueira, M. M. Frigo, M. V. C. Calça, D. C. Malagueta, and E. Z. Godinho, "Predictor Information Content Versus Algorithm Choice in Machine Learning Estimation of Daily Solar Energy: A Temporally Validated Benchmark for Ten Brazilian Cities," submitted to *IEEE Access*, 2026.

The DOI above (10.5281/zenodo.23710564) always resolves to the latest version of this archive. Version 1.0.0 is 10.5281/zenodo.23710565; each later version receives its own DOI on Zenodo.

The study benchmarks six regression models across three nested predictor sets for daily all-sky solar energy at ten Brazilian state capitals, using NASA/POWER data:

- **Models:** linear regression, CART, SVR, random forest, gradient boosted trees and an additive spline (GAM-type) model.
- **Predictor sets:** meteorological (F0); + astronomical (F1); + satellite cloud amount, as an upper bound (F2).
- **Validation:** strict temporal validation. Training, tuning and model selection use 2020–2023 only; 2024 and 2025 are independent test years.
- **Evaluation:** skill scores against climatology and persistence, and Diebold–Mariano tests with HAC variance and Holm correction.

## Repository structure

```
data/raw/                       NASA/POWER daily point data, 10 cities, 2020-01-01 to 2025-12-31 (retrieved 2026-10-07)
src/00_download_power_data.py   (optional) re-download the data from the POWER API; --check compares with data/raw/
src/01_run_pipeline.py          training, tuning, ex-ante selection, test metrics, DM tests, importance, shift diagnostics
src/02_make_result_figures.py   Figs. 2, 4, 5, 6, 7, 8 and supplementary Figs. S1–S2
src/03_make_map.py              Fig. 1 (downloads Natural Earth boundaries, pinned commit, on first run)
src/04_make_workflow_figure.py  Fig. 3
src/05_make_supplementary.py    supplementary workbook (Tables S1–S5)
src/06_paper_statistics.py      every number quoted in the text, tables and captions (paper_statistics.txt, paper_numbers.csv)
src/07_selected_summary.py      selected model per site, predictor set and test year (selected_summary.csv, Table IV)
results/tables/                 all result tables (CSV) and daily predictions (CSV.gz)
results/figures/                all figures (PNG, 600 dpi)
results/supplementary/          Supplementary_Tables_S1-S5.xlsx
```

The legacy Colab notebook of the first version of the pipeline (random hold-out era, not used in the paper) was removed in v1.1.0; it remains available in version 1.0.0 (`legacy/`).

## Reproducing the results

Requires Python ≥ 3.10. The versions used for the v1.1.0/v1.1.1 verification are pinned in `requirements-lock.txt`.

```bash
pip install -r requirements.txt        # or: pip install -r requirements-lock.txt
python src/01_run_pipeline.py          # ~15–20 min on 2 CPU cores (~9 min on 8)
python src/07_selected_summary.py
python src/02_make_result_figures.py
python src/03_make_map.py
python src/04_make_workflow_figure.py
python src/05_make_supplementary.py
python src/06_paper_statistics.py
```

All scripts use paths relative to the repository root, so they can be run from any folder. The random seed is fixed at 42. The pipeline is deterministic: two independent executions in clean environments reproduced every cell of the stored result tables at the published precision (five decimals), and the daily predictions of two runs differed by less than 10⁻¹⁴ kWh·m⁻²·day⁻¹ (floating-point summation order in the random forest). Because `daily_predictions.csv.gz` stores five decimals, a few random-forest values whose full-precision difference straddles a rounding boundary can differ by 10⁻⁵ between runs (six of 197,370 in the v1.1.0 checks); the compressed file is therefore not byte-identical across runs.

The PNG files in `results/figures/` are the files printed in the paper. Re-running the figure scripts on another platform reproduces the same content; text placement may differ by a few pixels because font rasterization depends on the platform.

### Correspondence between figure files and the paper

| File | Paper |
|---|---|
| `Fig1_study_area.png` | Fig. 1 |
| `Fig2_correlation.png` | Fig. 2 |
| `Fig3_workflow.png` | Fig. 3 |
| `Fig4_R2_heatmap_2024.png` | Fig. 4 |
| `Fig5_skill.png` | Fig. 5 |
| `Fig6_timeseries_F1_2024.png` | Fig. 6 |
| `Fig7_shift_bias.png` | Fig. 7 |
| `Fig8_importance.png` | Fig. 8 |
| `FigS1_R2_heatmap_2025.png`, `FigS2_timeseries_F1_2025.png` | Figs. S1 and S2 (supplementary) |

## Data

- **Source:** NASA Langley Research Center POWER Project, daily point API, Renewable Energy community, local solar time (https://power.larc.nasa.gov).
- **Target:** `ALLSKY_SFC_SW_DWN`, in kWh·m⁻²·day⁻¹.
- **Predictors:** `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `WS2M`, `PS`, `PRECTOTCORR`, `TOA_SW_DWN` and `CLOUD_AMT`.
- **Snapshot:** the files in `data/raw/` are the exact inputs used in the paper (retrieved on 2026-10-07). POWER products may be reprocessed, so a fresh download can differ. `python src/00_download_power_data.py --check DIR` downloads the data to `DIR` and reports the largest difference per variable; a check on 2026-12-09 (POWER API v2.10.5) returned files identical to the snapshot.

| City | Region | Lat (°) | Lon (°) |
|---|---|---|---|
| Manaus | North | −3.119 | −60.022 |
| Fortaleza | Northeast | −3.732 | −38.527 |
| Recife | Northeast | −8.054 | −34.881 |
| Brasília | Center-West | −15.794 | −47.882 |
| Cuiabá | Center-West | −15.601 | −56.097 |
| Belo Horizonte | Southeast | −19.917 | −43.935 |
| Rio de Janeiro | Southeast | −22.907 | −43.173 |
| São Paulo | Southeast | −23.550 | −46.633 |
| Curitiba | South | −25.428 | −49.273 |
| Porto Alegre | South | −30.035 | −51.218 |

## Main output files

| File | Content |
|---|---|
| `results/tables/results_all.csv` | MAE, RMSE, nRMSE, MBE, R² and skill vs. climatology/persistence for all 360 runs (10 sites × 3 predictor sets × 6 models × 2 test years). `is_selected` marks the ex-ante selected model and `is_oracle` the test-optimal one. The SVR model is labelled `SVM` in the CSV files. |
| `results/tables/selected_summary.csv` | The 60 ex-ante selected models with Holm-adjusted significance against climatology (`sig_c`, `ph_c`) and persistence (`sig_p`, `ph_p`). |
| `results/tables/diebold_mariano.csv` | DM tests of every model vs. climatology and persistence, with Holm-adjusted p-values for the selected models. |
| `results/tables/grouped_permutation_importance_F1.csv` | Grouped permutation importance (RF and selected F1 model). |
| `results/tables/covariate_shift.csv` | Test-minus-training means of target and predictors. |
| `results/tables/daily_predictions.csv.gz` | Daily estimates of every model, observations (`_obs`), climatology (`_clim`) and persistence (`_pers`) for the test years. |
| `results/tables/paper_numbers.csv` | Every quantity quoted in the paper, at full precision, with its source. |

## Citation

If you use this material, please cite the article (once published) and this archive. See `CITATION.cff`, or use the "Cite this repository" button on GitHub.

## Funding

National Council for Scientific and Technological Development (CNPq), Brazil — Grant 401718/2023-9 (CNPq/MCTI Call No. 10/2023, Category A, Emerging Groups). NASA/POWER data are provided by the NASA Langley Research Center POWER Project, funded through the NASA Earth Science/Applied Science Program.

## License

- **Code** (`src/`): MIT License (see `LICENSE`).
- **Results and figures** (`results/`): Creative Commons Attribution 4.0 International (CC BY 4.0) (see `results/LICENSE`).
- **NASA/POWER data** (`data/raw/`): redistributed under NASA's open data policy; please also acknowledge the POWER Project.

## Authors

Fernando de Lima Caneppele (USP, corresponding), Camila Piacitelli Tieghi (FATEC Botucatu), Carlos Eduardo Camargo Nogueira (UNIOESTE), Jair Antonio Cruz Siqueira (UNIOESTE), Murilo Miceno Frigo (IFMS), Marcus Vinícius Contes Calça (SENAI São Paulo University Center), Diego Cunha Malagueta (UFRJ) and Emmanuel Zullo Godinho (PUC-Rio).

## Contact

Fernando de Lima Caneppele — University of São Paulo (FZEA/USP) — caneppele@usp.br — ORCID [0000-0003-4498-8682](https://orcid.org/0000-0003-4498-8682)
