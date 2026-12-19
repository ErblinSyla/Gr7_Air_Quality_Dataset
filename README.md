# Gr7_Air_Quality_Dataset

Data preparation and visualization (FIEK, University of Prishtina, 2026/27) – Group 7.

- **Phase I:** data preprocessing → `reports/report_phase1.md`
- **Phase II:** anomaly detection – point, contextual and collective (temporal) anomalies, and avoiding false
  discoveries among them → `reports/report_phase2.md`

## Data set
EEA Air Quality, country XK (Kosovo), E1a series (verified hourly measurements), 2019-01-01 → 2024-12-30:
12 stations, 8 pollutants (SO2, PM10, PM2.5, O3, NO2, NOx, CO, NO), 4,261,594 rows.
Source: EEA Air Quality Download Service (country XK, E1a) and the EEA station metadata (`DataExtract.csv`). Licence: CC BY 4.0 (© European Environment Agency).

The data is not stored in git. Place it as follows before running:

```
data/raw/E1a/*.parquet          # 93 files, one per station × pollutant
data/raw/metadata/*.csv         # EEA station metadata (DataExtract.csv)
```

## How to run
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
.venv/Scripts/python run_all.py
```
The full pipeline runs in about fifteen minutes and writes `reports/report_phase1.md` and `reports/report_phase2.md`.
One phase can be run with `.venv/Scripts/python run_all.py phase1` or `... phase2` (phase II reads the daily means of
phase I, so phase I must have run once). Single steps can be re-run with e.g. `.venv/Scripts/python run_all.py p3`
(each step reads the output of the previous one; the report of a phase is rebuilt only when all its steps run).

## Phase II: Exploratory Data Analysis
The EDA is step `eda` of Phase II. `python run_all.py phase2` runs it before anomaly detection and includes its section in `reports/report_phase2.md`. Phase I must have produced `data/gold/sample_10pct.parquet`.

```powershell
.\.venv\Scripts\python.exe run_all.py phase2
```

The standalone `.venv/Scripts/python run_eda.py` refreshes only the EDA section and its tables/figures; pass
`--input path\to\sample.parquet` to analyze another compatible sample. It does not change the input. The full
Phase II run rebuilds the integrated report after running all Phase II steps.

## Phase III: data for Power BI
```bash
.venv/Scripts/python export_powerbi.py
```
Writes clean CSV tables (star schema) to `data/powerbi/`: `dim_station`, `dim_pollutant` (WHO 2021 24-hour
guidelines, EU daily limits), `dim_date`, `fact_daily` (one row per station × pollutant × day; `daily_mean` = measured,
valid days only), `fact_hourly_profile` (mean by hour of the day), `fact_anomaly_day` / `fact_anomaly_type` (verified
anomaly catalogue of phase II) and `fact_station_day_pca` (station-days in the plane of the first two principal
components). `powerbi/theme_gr7.json` is the report theme (View → Themes → Browse for themes).

```bash
.venv/Scripts/python powerbi/export_powerbi_multidim.py
```
Writes the tables of the pages "Të dhënat shumëdimensionale" and "Analiza me AI" to `data/powerbi/`:
`fact_correlation` (Pearson and Spearman of the 6 pollutants, all year and per season), `fact_profile_z` (z-scores of
the station-day means by point status, for the parallel-coordinates profile), `dim_pca_variance` (explained variance of
PC1 and PC2) and `fact_hourly_sample` (the 10% hourly sample with time of day, day type, season and heating season, for
Key Influencers and the Decomposition Tree).

## Tests
```bash
.venv/Scripts/python -m pytest -q
```
`tests/test_formulas.py` checks the preprocessing formulas against the numeric examples of the lecture slides
(min-max, z-score, decimal scaling, smoothing by binning, χ² test). `tests/test_outputs.py` checks every assignment
requirement on the pipeline outputs (run `run_all.py` first). `tests/test_outlier_methods.py` checks that the outlier
detection functions reproduce the results of the exercises (KNN customers, LOF and K-Means with `make_blobs`) and
the lecture examples (Grubbs' test, Mahalanobis vs Euclidean distance);
`tests/test_outputs_phase2.py` checks the phase II outputs (flags, evaluations, catalogue, report).
`tests/test_false_discoveries.py` checks the statistics of o5 on known examples (Bonferroni and, as a comparison,
Benjamini–Hochberg on the example of the 1995 paper, Pearson's skewness coefficient SK2, Bayes' base-rate formula,
uniform χ² p-values for Gaussian data, stability) and the verified catalogue.

## Structure
Every step has three modules with the same name, one per responsibility; each folder has a `first_phase/` and a
`second_phase/` subfolder:

| Folder | Responsibility |
|---|---|
| `src/steps/` | data processing only: read, clean, compute, save data and tables |
| `src/figures/` | figures only |
| `src/sections/` | report text only (Markdown) |

| Phase | Step | Requirement |
|---|---|---|
| I | `p1_collection_types_quality` | data collection, data types, data quality |
| I | `p2_integration_cleaning` | integration, cleaning |
| I | `p3_missing_values` | identification and treatment strategy for missing values |
| I | `p4_aggregation_sampling` | aggregation, sampling |
| I | `p5_features_transformation_reduction` | feature subset selection, feature creation, discretization and binarization, transformation, dimensionality reduction |
| I | `x_beyond_lectures` | appendix (optional, beyond the lectures): MCAR check, RMSE, Kolmogorov–Smirnov, Yeo-Johnson, mutual information |
| II | `common` | shared parts of phase II: station-day feature space, scaling, percentile threshold, robust z-score, precision / recall / F1, PR-AUC / ROC-AUC |
| II | `o1_point_anomalies` | point anomalies of the station-days: KNN distance (k, Euclidean vs Manhattan, mean vs k-th), LOF (n_neighbors), K-Means (K, elbow), Mahalanobis (classic vs robust covariance, log values, χ² threshold), one-class SVM (gamma, nu), Isolation Forest as comparison (max_samples, trees), threshold incl. sensitivity to the injected share, combination rules; evaluated with injected gain errors, zero readings and PM2.5 > PM10 |
| II | `o2_contextual_anomalies` | contextual anomalies: robust z-score and LOF on the residuals of the context profile; contexts from station to station × month × day type and the regional level of the day (weather proxy); evaluated with injected wrong-season and wrong-station days |
| II | `o3_collective_anomalies` | collective anomalies of the hourly series: isolated spike (threshold), stuck sensor (run length), drift (window, threshold); evaluated with injected faults and checked against the phase I rules |
| II | `o4_anomaly_summary` | catalogue of all anomalies, overlap of the types, where and when they occur; `sections/second_phase/summary.py` writes the 1–2 page summary at the start of the report |
| II | `o5_false_discoveries` | avoiding false discoveries: the rules on null data (multiple testing), base-rate fallacy (Bayes), winner's curse (fresh injections); every detection checked with independent evidence – significance (robust Mahalanobis on log values, Bonferroni as in Grubbs' test) and stability (repeated SRSWOR samples) for point and contextual anomalies, corroboration by another analyzer for spikes, raw signal for stuck sensors – each check chosen on the selection seeds and reported on fresh seeds; verdict per detection (false discovery, measurement error, real event, undetermined) |

Other files: `src/utils.py` (shared helpers), `run_all.py` (runs steps → figures → sections and builds the report),
`config.yaml` (all paths and parameters).

Data layers: `data/bronze` (correct types) → `data/silver` (integrated, cleaned) → `data/gold` (hourly grid with
imputation, aggregates, sample, features; phase II: `anomalies_point`, `anomalies_contextual`,
`anomalies_temporal` and `anomaly_catalogue` with scores and 0/1 flags, `anomaly_catalogue_verified` and
`anomalies_temporal_verified` with the verdict of every detection; no value is changed).

Outputs: `reports/report_phase1.md` and `reports/report_phase2.md` (full reports), `reports/sections/` (one section per script),
`reports/tables/` (CSV tables; phase II: `o1_*`–`o4_*`), `reports/figures/` (PNG figures), `reports/lineage.csv` (rows and nulls per step).
