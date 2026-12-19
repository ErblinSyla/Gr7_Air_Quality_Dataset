"""Export the tables of the Phase-III Power BI pages "Të dhënat shumëdimensionale" and "Analiza me AI".

Complements export_powerbi.py: it reads the Phase-I/II outputs in data/silver and data/gold, so run the
pipeline (and export_powerbi.py) first.

Run from the repository root:
    python powerbi/export_powerbi_multidim.py

Output (generated under the ignored data/ directory):
    data/powerbi/fact_correlation.csv    pollutant pair x season: Pearson and Spearman of the station-day means
                                         of 6 pollutants (correlation matrix)
    data/powerbi/fact_profile_z.csv      station-day x pollutant in long form: z-score (same standardization as
                                         the PCA of the outlier step) with the point status (parallel coordinates)
    data/powerbi/dim_pca_variance.csv    explained variance of PC1 and PC2 (axis titles of the PCA scatter)
    data/powerbi/fact_hourly_sample.csv  10% hourly sample with explainers (time of day, day type, season,
                                         heating season, station type) for Key Influencers / Decomposition Tree

Category labels are in Albanian because the report is in Albanian.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold"
OUT = ROOT / "data" / "powerbi"

FEATURES = ["PM10", "PM2_5", "NO2", "O3", "SO2", "CO"]
LABEL = {"PM2_5": "PM2.5"}
ORDER = {p: i for i, p in enumerate(["PM2.5", "PM10", "NO2", "O3", "SO2", "CO"])}
SEASON_SQ = {"winter": "dimër", "spring": "pranverë", "summer": "verë", "autumn": "vjeshtë"}
SEASON_ORDER = {"dimër": 1, "pranverë": 2, "verë": 3, "vjeshtë": 4, "gjithë vitin": 0}
HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4]
WHO_PM25_24H = 15  # WHO 2021 guideline, µg/m³


def write(df: pl.DataFrame, name: str) -> None:
    df.write_csv(OUT / f"{name}.csv", datetime_format="%Y-%m-%d %H:%M:%S")
    print(f"{name}: {df.height:,} rows")


def load_station_days(stations: pl.DataFrame) -> pl.DataFrame:
    """Station-day means with the point-anomaly status (normal or the verified verdict)."""
    point = pl.read_parquet(GOLD / "anomalies_point.parquet")
    verdict = pl.read_parquet(GOLD / "anomaly_catalogue_verified.parquet").select("station_id", "date", "point_verdict")
    return (point.join(verdict, on=["station_id", "date"], how="left")
            .with_columns(pl.when(~pl.col("point_anomaly")).then(pl.lit("normal"))
                          .otherwise(pl.col("point_verdict")).alias("point_status"),
                          pl.col("season").cast(pl.String).replace(SEASON_SQ).alias("season_sq")))


def correlation(point: pl.DataFrame) -> pl.DataFrame:
    """Full square matrix per season (and all year), so the Matrix visual shows every cell."""
    rows = []
    groups = [("gjithë vitin", point), *[(s, point.filter(pl.col("season_sq") == s)) for s in SEASON_SQ.values()]]
    for season, sub in groups:
        x = sub.select(FEATURES).to_numpy()
        pear = np.corrcoef(x, rowvar=False)
        spear = spearmanr(x).statistic
        for i, a in enumerate(FEATURES):
            for j, b in enumerate(FEATURES):
                rows.append({"season": season, "season_order": SEASON_ORDER[season],
                             "pollutant_a": LABEL.get(a, a), "pollutant_b": LABEL.get(b, b),
                             "order_a": ORDER[LABEL.get(a, a)], "order_b": ORDER[LABEL.get(b, b)],
                             "pearson_r": round(float(pear[i, j]), 3),
                             "spearman_rho": round(float(spear[i, j]), 3), "n_days": len(x)})
    return pl.DataFrame(rows)


def profile_z(point: pl.DataFrame, stations: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """z-scores of the 6 daily means in long form (one row per station-day x pollutant)."""
    x = point.select(FEATURES).to_numpy()
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    zdf = pl.DataFrame(z, schema=[f"z_{f}" for f in FEATURES])
    index = ["station_id", "date", "season_sq", "point_status", "score_lof"]
    wide = pl.concat([point.select(index), zdf], how="horizontal")
    long = (wide.unpivot(index=index, on=[f"z_{f}" for f in FEATURES], variable_name="pollutant", value_name="z")
            .with_columns(pl.col("pollutant").str.replace("z_", "").replace(LABEL))
            .with_columns(pl.col("pollutant").replace_strict(ORDER, return_dtype=pl.Int64).alias("pollutant_order"))
            .join(stations, on="station_id", how="left")
            .with_columns((pl.col("station_name") + " " + pl.col("date").cast(pl.String)).alias("day_label"))
            .rename({"season_sq": "season"})
            .with_columns(pl.col("season").replace_strict(SEASON_ORDER, return_dtype=pl.Int64).alias("season_order")))
    return long, z


def hourly_sample(stations: pl.DataFrame) -> pl.DataFrame:
    """The 10% stratified hourly sample with categorical explainers for the AI visuals."""
    ts = pl.col("ts_local")
    return (pl.read_parquet(GOLD / "sample_10pct.parquet")
            .with_columns(ts.dt.replace_time_zone(None))
            .with_columns(ts.dt.hour().alias("hour"), ts.dt.month().alias("month"), ts.dt.year().alias("year"),
                          ts.dt.date().alias("date"), ts.dt.truncate("1mo").dt.date().alias("month_start"),
                          pl.when(ts.dt.weekday() >= 6).then(pl.lit("fundjavë")).otherwise(pl.lit("ditë pune"))
                          .alias("day_type"),
                          pl.col("season").replace(SEASON_SQ))
            .with_columns(pl.when(pl.col("month").is_in(HEATING_MONTHS)).then(pl.lit("po")).otherwise(pl.lit("jo"))
                          .alias("heating_season"),
                          pl.when(pl.col("hour") < 6).then(pl.lit("1 natë (0–5)"))
                          .when(pl.col("hour") < 12).then(pl.lit("2 mëngjes (6–11)"))
                          .when(pl.col("hour") < 18).then(pl.lit("3 pasdite (12–17)"))
                          .otherwise(pl.lit("4 mbrëmje (18–23)")).alias("time_of_day"))
            .join(stations, on="station_id", how="left")
            .rename({"PM2_5": "PM2.5"})
            .with_columns(pl.col("season").replace_strict(SEASON_ORDER, return_dtype=pl.Int64).alias("season_order"))
            .with_columns(pl.when(pl.col("PM2.5").is_null()).then(None)
                          .when(pl.col("PM2.5") > WHO_PM25_24H).then(pl.lit("mbi 15")).otherwise(pl.lit("deri 15"))
                          .alias("pm25_vs_who"))
            .select("station_id", "station_name", "station_type", "ts_local", "date", "month_start", "year", "month",
                    "hour", "time_of_day", "day_type", "season", "season_order", "heating_season",
                    "PM2.5", "PM10", "NO2", "O3", "SO2", "CO", "pm25_vs_who"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stations = pl.read_parquet(ROOT / "data" / "silver" / "stations.parquet").select(
        "station_id", "station_name", "station_type")
    point = load_station_days(stations)

    write(correlation(point), "fact_correlation")
    long, z = profile_z(point, stations)
    write(long, "fact_profile_z")
    pca = PCA(n_components=2).fit(z)  # same input as the PCA of the outlier step
    write(pl.DataFrame({"component": ["PC1", "PC2"],
                        "explained_variance_pct": np.round(pca.explained_variance_ratio_ * 100, 1)}),
          "dim_pca_variance")
    write(hourly_sample(stations), "fact_hourly_sample")
    print(f"Done: {OUT}")


if __name__ == "__main__":
    main()
