# Data sources

| Dataset | Use | Access |
|---|---|---|
| ERA5 reanalysis (hourly, 0.25 deg; pressure levels and single levels) | 44 predictor features | Copernicus Climate Data Store, https://cds.climate.copernicus.eu |
| ISS-LIS V2.1 Final Science Data (2019-2021) | Lightning labels | NASA GHRC DAAC, https://ghrc.nsstc.nasa.gov |
| WWLLN Monthly Thunder Hours | Independent cross-sensor validation (2021) | Data provider (see the manuscript's Data availability section) |

## Domain and period
5S-42N, 55E-105E; 37,989 grid cells at 0.25 deg; 2019-2021.
Train 2019, validation 2020, test 2021.

## Processing order
1. `src/era5_iss_fusion_v11.py`: fuse ERA5 with ISS-LIS labels into the hourly feature table.
2. `src/ml_pipeline_v6_kan.py`: train and evaluate LR, RF, XGBoost, KAN and BiLSTM-Attn.
3. `src/generate_figures_journal.py`: regenerate the manuscript figures (uses `src/figure_style.py`).

Large intermediates (feature tables, model checkpoints) are not stored in this repository; see the Zenodo record.
