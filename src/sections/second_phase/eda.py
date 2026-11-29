"""Interpretation of the Phase II exploratory data analysis."""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from utils import CFG, md


def _correlation(result: SimpleNamespace, a: str, b: str) -> float | None:
    row = result.correlations.filter(
        ((pl.col("pollutant_a") == a) & (pl.col("pollutant_b") == b))
        | ((pl.col("pollutant_a") == b) & (pl.col("pollutant_b") == a))
    )
    return row["pearson_r"][0] if row.height else None


def render(result: SimpleNamespace, figs: dict[str, str]) -> str:
    """Write the EDA findings from the computed tables rather than hard-coded values."""
    strongest = result.correlations.head(5)
    nox_no = _correlation(result, "NOx", "NO")
    pm_pair = _correlation(result, "PM10", "PM2_5")
    ozone_nitrogen = _correlation(result, "O3", "NO")
    ozone_pm = _correlation(result, "O3", "PM2_5")
    ozone_so2 = _correlation(result, "O3", "SO2")
    corr_text = lambda value: "not available" if value is None else f"{value:.2f}"  # noqa: E731
    return f"""
## 0. Exploratory data analysis

This section describes the Phase I p4 stratified hourly sample ({result.n_rows:,} rows). The p4 sample is built from
`value_imputed`, so it can contain values imputed by Phase I p3; remaining nulls are reported per pollutant. The EDA
reads the sample without changing it. Pollutant names and units come from `config.yaml`; station type is joined from
Phase I station metadata, and the heating-season flag uses the configured October–April months.

### Distribution and group composition

The summary table reports sample size, remaining missing values, mean, median, sample standard deviation and variance,
minimum/maximum, and the 5th/25th/75th/95th percentiles. Category counts are saved in `tables/p2_eda_categorical_counts.csv`.

{md(result.summary)}

The means exceed the medians for PM10 ({result.summary.filter(pl.col('pollutant') == 'PM10')['mean'][0]:.2f} vs
{result.summary.filter(pl.col('pollutant') == 'PM10')['median'][0]:.2f} µg/m³) and NO
({result.summary.filter(pl.col('pollutant') == 'NO')['mean'][0]:.2f} vs
{result.summary.filter(pl.col('pollutant') == 'NO')['median'][0]:.2f} µg/m³), consistent with right-tailed concentration
distributions. The station, station-type, season and heating-season counts are available in the categorical table.

### Pollutant relationships

The Pearson matrix in Phase I p5 already describes overall linear association. This EDA keeps it as a reference and
adds pairwise sample counts and scatter plots; further distribution-aware and seasonal comparisons are added in the
following analyses. The strongest absolute Pearson pairs in this sample are:

| Pollutant A | Pollutant B | Complete pairs | Pearson r |
|---|---|---:|---:|
{''.join(f"| {r['pollutant_a']} | {r['pollutant_b']} | {r['complete_pairs']:,} | {r['pearson_r']:.3f} |\n" for r in strongest.iter_rows(named=True))}

The NOx–NO association is r = {corr_text(nox_no)}; it is partly expected because Phase I uses the relation
NOx ≈ NO2 + {CFG['quality']['no_to_no2']} × NO. The PM10–PM2.5 association (r = {corr_text(pm_pair)}) is also
structurally plausible because PM2.5 is a subset of PM10. Neither association is a new causal discovery. O3 is
negatively associated with NO (r = {corr_text(ozone_nitrogen)}) and PM2.5 (r = {corr_text(ozone_pm)}), while its
association with SO2 is weak (r = {corr_text(ozone_so2)}). These are descriptive correlations; they do not establish
that one pollutant caused another or identify an emission source. Atmospheric chemistry and seasonal or station
composition may contribute and need separate evidence.

{figs['correlation']}
{figs['particulate']}
{figs['nitrogen']}
"""