"""Phase III: exports the gold data of phases I–II as clean CSV tables (star schema) for Power BI.

Power BI reads CSV without problems, while the Parquet files use types it does not know (Categorical, Enum, time
zones) and the hourly table has ~4 million rows. The export keeps every table small and ready for visuals:

dimensions
  dim_station.csv     12 stations: name, town, coordinates, altitude, type and area (for the map and the slicers)
  dim_pollutant.csv   8 pollutants: label, unit, WHO 2021 24-hour guideline, EU daily limit value
  dim_date.csv        one row per day: year, month, season, heating season, weekday / weekend
facts
  fact_daily.csv          station × pollutant × day: daily mean and maximum, valid hours, measured or imputed
  fact_hourly_profile.csv station × pollutant × year × month × hour × day type: mean of the measured hours
                          (month_start links it to dim_date)
  fact_anomaly_day.csv    verified anomaly catalogue of phase II (o5): one row per station-day with its verdict
  fact_anomaly_type.csv   the same in long form: one row per station-day × anomaly type (detected / confirmed)
  fact_station_day_pca.csv station-days in the plane of the first two principal components (o1) with the six
                           pollutants and the point-anomaly flags (high-dimensional view)

Usage: python export_powerbi.py   (phases I and II must have run; writes data/powerbi/*.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import polars as pl  # noqa: E402

from utils import CFG, DATA, SEASONS, scan  # noqa: E402

OUT = DATA / "powerbi"
LABEL = {"PM2_5": "PM2.5"}
PB = CFG["powerbi"]


def save(df: pl.DataFrame, name: str) -> None:
    """Write one table as UTF-8 CSV with ISO dates (Power BI detects the types by itself)."""
    df.write_csv(OUT / f"{name}.csv", datetime_format="%Y-%m-%d %H:%M:%S")
    print(f"{name}: {df.height:,} rows")


def label(col: str = "pollutant") -> pl.Expr:
    """Readable pollutant name (PM2_5 → PM2.5)."""
    return pl.col(col).cast(pl.String).replace(LABEL)


def dim_station() -> pl.DataFrame:
    return (pl.read_parquet(DATA / "silver" / "stations.parquet")
            .select("station_id", "station_name", "town", "lat", "lon", "altitude_m", "station_type", "station_area")
            .with_columns((pl.col("station_name") + " (" + pl.col("station_type") + ")").alias("station_label"))
            .sort("station_id"))


def dim_pollutant() -> pl.DataFrame:
    units = {p["name"]: p["unit"] for p in CFG["pollutants"].values()}
    return pl.DataFrame([{"pollutant": label_of(p), "pollutant_code": p, "unit": units[p],
                          "who_24h_guideline": PB["who_24h"].get(p), "eu_daily_limit": PB["eu_daily"].get(p),
                          "sort_order": i} for i, p in enumerate(PB["order"])])


def label_of(p: str) -> str:
    return LABEL.get(p, p)


def dim_date(start, end) -> pl.DataFrame:
    heating = CFG["time"]["heating_months"]
    return (pl.DataFrame({"date": pl.date_range(start, end, "1d", eager=True)})
            .with_columns(pl.col("date").dt.year().alias("year"), pl.col("date").dt.month().alias("month"),
                          pl.col("date").dt.strftime("%b").alias("month_name"),
                          pl.col("date").dt.truncate("1mo").alias("month_start"),
                          pl.col("date").dt.weekday().alias("weekday"),
                          pl.col("date").dt.strftime("%a").alias("weekday_name"))
            .with_columns(pl.col("month").replace_strict(SEASONS, return_dtype=pl.String).alias("season"),
                          pl.col("month").is_in(heating).alias("heating_season"),
                          pl.when(pl.col("weekday") >= 6).then(pl.lit("weekend")).otherwise(pl.lit("weekday"))
                          .alias("day_type")))


def fact_daily() -> pl.DataFrame:
    """One row per station × pollutant × day (gold/daily has one row per source, which would count every day twice).

    daily_mean / daily_max: measured hours only, null unless the day is valid (≥ 18 valid hours, step p4) – the data
    of the analyses of phase II. daily_mean_with_imputation: the same day after the imputation of phase I.
    """
    daily = scan("gold", "daily").select(pl.col("station_id").cast(pl.String), label(), "date", "source", "mean",
                                         "max", "valid_hours", "valid_day").collect()
    key = ["station_id", "pollutant", "date"]
    measured = daily.filter(pl.col("source") == "measured").select(
        *key, pl.when("valid_day").then(pl.col("mean")).alias("daily_mean"),
        pl.when("valid_day").then(pl.col("max")).alias("daily_max"), "valid_hours", "valid_day")
    imputed = daily.filter(pl.col("source") == "imputed").select(
        *key, pl.when("valid_day").then(pl.col("mean")).alias("daily_mean_with_imputation"))
    return measured.join(imputed, on=key, how="left").sort(key)


def fact_hourly_profile() -> pl.DataFrame:
    """Mean of the measured (not imputed) hours by hour of the local day: the daily cycle of every pollutant."""
    return (scan("gold", "hourly_long")
            .filter((pl.col("status") == "ok") & pl.col("value").is_not_null())
            .with_columns(pl.col("ts_local").dt.year().alias("year"), pl.col("ts_local").dt.month().alias("month"),
                          pl.col("ts_local").dt.hour().alias("hour"),
                          pl.when(pl.col("ts_local").dt.weekday() >= 6).then(pl.lit("weekend"))
                          .otherwise(pl.lit("weekday")).alias("day_type"))
            .group_by(pl.col("station_id").cast(pl.String), pl.col("pollutant").cast(pl.String), "year", "month",
                      "hour", "day_type")
            .agg(pl.col("value").mean().alias("mean_value"), pl.len().alias("hours"))
            .with_columns(label(), pl.date(pl.col("year"), pl.col("month"), 1).alias("month_start"))
            .sort("station_id", "pollutant", "year", "month", "day_type", "hour").collect())


def fact_anomaly_day() -> pl.DataFrame:
    types = ["point", "contextual", "spike", "stuck sensor"]
    cat = scan("gold", "anomaly_catalogue_verified").collect()
    detected = pl.concat_list(pl.when(pl.col(t)).then(pl.lit(t)) for t in types).list.drop_nulls().list.join(" + ")
    return (cat.select("station_id", "date", "verdict", "removed", "reason", *types,
                       *[f"{t} confirmed" for t in types], "p_point", "stability_point",
                       "p_contextual", "stability_contextual")
            .with_columns(detected.alias("detected_types"),
                          pl.sum_horizontal(types).alias("n_types"))
            .rename({t: f"is_{t.replace(' ', '_')}" for t in types}
                    | {f"{t} confirmed": f"{t.replace(' ', '_')}_confirmed" for t in types}))


def fact_anomaly_type() -> pl.DataFrame:
    types = ["point", "contextual", "spike", "stuck sensor"]
    cat = scan("gold", "anomaly_catalogue_verified").collect()
    rows = [cat.filter(pl.col(t)).select("station_id", "date", "verdict", pl.lit(t).alias("anomaly_type"),
                                         pl.col(f"{t} confirmed").alias("confirmed")) for t in types]
    return pl.concat(rows).sort("station_id", "date", "anomaly_type")


def fact_station_day_pca() -> pl.DataFrame:
    point = scan("gold", "anomalies_point").collect()
    verdict = scan("gold", "anomaly_catalogue_verified").select("station_id", "date", "point_verdict").collect()
    return (point.select("station_id", "date", "PM10", pl.col("PM2_5").alias("PM2.5"), "NO2", "O3", "SO2", "CO",
                         "season", "pc1", "pc2", "score_lof", "n_methods", "point_anomaly",
                         pl.col("driver").replace(LABEL))
            .join(verdict, on=["station_id", "date"], how="left")
            .with_columns(pl.when(~pl.col("point_anomaly")).then(pl.lit("normal"))
                          .otherwise(pl.col("point_verdict")).alias("point_status"))
            .drop("point_verdict"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = fact_daily()
    save(dim_station(), "dim_station")
    save(dim_pollutant(), "dim_pollutant")
    save(dim_date(daily["date"].min(), daily["date"].max()), "dim_date")
    save(daily, "fact_daily")
    save(fact_hourly_profile(), "fact_hourly_profile")
    save(fact_anomaly_day(), "fact_anomaly_day")
    save(fact_anomaly_type(), "fact_anomaly_type")
    save(fact_station_day_pca(), "fact_station_day_pca")
    print(f"Done: {OUT}")


if __name__ == "__main__":
    main()
