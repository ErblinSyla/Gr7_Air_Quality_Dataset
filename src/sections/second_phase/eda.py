"""Interpretation of the Phase II exploratory data analysis."""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from utils import CFG, md

SEASONS = ["winter", "spring", "summer", "autumn"]


def _pair(result: SimpleNamespace, a: str, b: str) -> pl.DataFrame:
    """Return one overall pollutant pair regardless of column order."""
    return result.correlations.filter(
        ((pl.col("pollutant_a") == a) & (pl.col("pollutant_b") == b))
        | ((pl.col("pollutant_a") == b) & (pl.col("pollutant_b") == a))
    )


def _seasonal_pairs(result: SimpleNamespace) -> pl.DataFrame:
    """Select the seasonal ozone associations discussed in the report."""
    conditions = [
        ((pl.col("pollutant_a") == a) & (pl.col("pollutant_b") == b))
        | ((pl.col("pollutant_a") == b) & (pl.col("pollutant_b") == a))
        for a, b in (("O3", "NO2"), ("O3", "NO"), ("O3", "SO2"))
    ]
    selected = result.seasonal_correlations.filter(pl.any_horizontal(conditions))
    return (selected.with_columns(pl.concat_str("pollutant_a", pl.lit("–"), "pollutant_b").alias("pair"))
            .with_columns(pl.col("season").replace_strict({s: i for i, s in enumerate(SEASONS)}).alias("order"))
            .sort("order", "pair").select("season", "pair", "complete_pairs", "pearson_r", "spearman_rho"))


def _value(result: SimpleNamespace, a: str, b: str, column: str) -> float | None:
    row = _pair(result, a, b)
    return row[column][0] if row.height else None


def render(result: SimpleNamespace, figs: dict[str, str]) -> str:
    """Write data-driven EDA findings and caveats into the Phase II report."""
    strongest = result.correlations.head(5)
    nox_no = _value(result, "NOx", "NO", "pearson_r")
    pm_pair = _value(result, "PM10", "PM2_5", "pearson_r")
    ozone_no = _pair(result, "O3", "NO")
    ozone_no2 = _pair(result, "O3", "NO2")
    ozone_so2 = _pair(result, "O3", "SO2")
    nitrogen_pair = _value(result, "NO2", "NO", "pearson_r")
    pm_seasons = (result.grouped.filter((pl.col("pollutant") == "PM2_5") & (pl.col("grouping") == "season"))
                  .sort(pl.col("mean"), descending=True))
    pm_heating = result.grouped.filter(
        (pl.col("pollutant") == "PM2_5") & (pl.col("grouping") == "heating_season"))
    pm_types = (result.grouped.filter(
        (pl.col("pollutant") == "PM2_5") & (pl.col("grouping") == "station_type"))
        .sort(pl.col("mean"), descending=True))
    heat = pm_heating.filter(pl.col("group") == "True")["mean"][0]
    nonheat = pm_heating.filter(pl.col("group") == "False")["mean"][0]
    highest_season = pm_seasons.row(0, named=True)
    lowest_season = pm_seasons.row(-1, named=True)
    highest_type = pm_types.row(0, named=True)
    lowest_type = pm_types.row(-1, named=True)
    seasonal = _seasonal_pairs(result)
    correlation_rows = "".join(
        f"| {r['pollutant_a']} | {r['pollutant_b']} | {r['complete_pairs']:,} | "
        f"{r['pearson_r']:.3f} | {r['spearman_rho']:.3f} |\n"
        for r in strongest.iter_rows(named=True))
    fmt = lambda value: "not available" if value is None else f"{value:.2f}"
    return f"""
## 0. Exploratory data analysis

This section describes the Phase I p4 stratified hourly sample ({result.n_rows:,} rows). P4 creates the sample from
`value_imputed`, so the pollutant columns include p3-imputed values where an interpolation or other approved method
was available; the remaining nulls are reported per pollutant. The EDA reads the sample without changing it. Pollutant
names and units come from `config.yaml`; station type is joined from Phase I station metadata, and the heating-season
flag uses the configured October–April months.

### Distribution and group composition

The summary includes mean and median, sample standard deviation and variance, five percentiles, **SK2 skewness**
(3 × (mean − median) / sample standard deviation), unbiased **Fisher excess kurtosis** (0 for a normal distribution),
**IQR** (Q3 − Q1), and **coefficient of variation** (sample standard deviation / mean × 100%). SK2 is the Pearson
median coefficient used in the lecture; positive values indicate a longer right tail. These statistics describe shape
and spread, not data quality or causal mechanisms.

{md(result.summary.select("pollutant", "unit", "count", "missing", "mean", "median", "sk2",
                           "excess_kurtosis", "iqr", "cv_pct"))}

The mean is notably above the median for PM10 (23.22 vs 15.97 µg/m³) and NO (9.15 vs 2.76 µg/m³), consistent with
right-tailed distributions. The log1p histograms show the body and tail together. The seasonal boxplots show PM2.5,
PM10, NO2 and O3 by season on the same transformed scale; fliers are hidden only to keep the boxes readable.

Grouped statistics are saved in `tables/p2_eda_grouped_statistics.csv` for station, station type, season and heating
season. For PM2.5, the highest seasonal mean is in {highest_season['group']} ({highest_season['mean']:.2f} µg/m³) and
the lowest is in {lowest_season['group']} ({lowest_season['mean']:.2f} µg/m³). The heating-season mean is
{heat:.2f} µg/m³ compared with {nonheat:.2f} µg/m³ for the rest of the year. By station type, {highest_type['group']}
has the highest sample mean ({highest_type['mean']:.2f} µg/m³) and {lowest_type['group']} the lowest
({lowest_type['mean']:.2f} µg/m³). These are descriptive differences; station type, season and heating are not
isolated causal factors in this analysis.

The category-count table below shows how the 10% sample is distributed across stations, station types, seasons and
heating months. This context matters when comparing group means: the sample is stratified by station and season, but
the groups do not necessarily have equal numbers of usable measurements for every pollutant.

{md(result.categories)}

{figs['distributions']}
{figs['seasonal_boxplots']}

### Pollutant relationships

Phase I p5 already reports overall Pearson correlation. Here we compare **Pearson r** (linear association, sensitive
to extreme values) with **Spearman rho** (rank association, less sensitive to magnitude outliers), and repeat the
correlations by season. Every pair uses complete observations for that pair; its sample size is included. Similar
Pearson and Spearman values suggest a monotonic association, while a difference can indicate that extreme values or
nonlinear shape affect the linear measure. Neither coefficient establishes causality.

| Pollutant A | Pollutant B | Complete pairs | Pearson r | Spearman rho |
|---|---|---:|---:|---:|
{correlation_rows}

The strong NOx–NO association (Pearson r = {fmt(nox_no)}) is partly expected because Phase I uses the relation
NOx ≈ NO2 + {CFG['quality']['no_to_no2']} × NO. PM10–PM2.5 is also strongly associated (r = {fmt(pm_pair)}); the
fine-particle fraction is part of total PM10. These relationships are useful checks but are not independent causal
discoveries. O3 is negatively associated with NO (r = {fmt(ozone_no['pearson_r'][0])}) and NO2
(r = {fmt(ozone_no2['pearson_r'][0])}), but its association with SO2 is weak (r = {fmt(ozone_so2['pearson_r'][0])}).
The negative ozone–nitrogen associations are consistent with ozone titration by NO, but these correlations alone do
not prove that mechanism; season, time of day and station mix can also affect them. The weak O3–SO2 result does not
support a source attribution to industry or power plants.

The seasonal table and figure show how the ozone relationships change across winter, spring, summer and autumn. The
sample has not been adjusted for time of day or station when calculating these correlations, so seasonal changes are
exploratory and may reflect changing composition as well as atmospheric chemistry.

{md(seasonal)}

{figs['correlation']}
{figs['seasonal_correlations']}

The PM10–PM2.5 scatter plot visualizes the strong positive association (Pearson r = {fmt(pm_pair)}); PM2.5 is a
component of PM10), while the NO2–NO plot shows a more moderate positive association (Pearson r =
{fmt(nitrogen_pair)}). The plots use a deterministic subset for readability; the reported correlations use all
available pairwise-complete observations. Neither scatter plot establishes a causal relationship.

{figs['particulate']}
{figs['nitrogen']}
"""
