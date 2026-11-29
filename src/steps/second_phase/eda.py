from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.stats import kurtosis, spearmanr

from utils import CFG, NAMES, ROOT, by_name, scan, table

POLLUTANTS = NAMES
UNITS = by_name("unit")


def _describe(values: np.ndarray) -> dict[str, float | int | None]:
    """Describe finite concentration values; kurtosis is unbiased Fisher excess kurtosis."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "std": None, "variance": None,
                "min": None, "p05": None, "q1": None, "q3": None, "p95": None, "max": None,
                "sk2": None, "excess_kurtosis": None, "iqr": None, "cv_pct": None}
    q05, q1, median, q3, q95 = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else None
    return {"count": int(values.size), "mean": mean, "median": float(median), "std": std,
            "variance": float(np.var(values, ddof=1)) if values.size > 1 else None,
            "min": float(np.min(values)), "p05": float(q05), "q1": float(q1), "q3": float(q3),
            "p95": float(q95), "max": float(np.max(values)),
            "sk2": 3 * (mean - float(median)) / std if std else None,
            "excess_kurtosis": float(kurtosis(values, fisher=True, bias=False))
            if values.size >= 4 and np.ptp(values) > 0 else None,
            "iqr": float(q3 - q1), "cv_pct": 100 * std / mean if std is not None and mean != 0 else None}


def summary_statistics(frame: pl.DataFrame) -> pl.DataFrame:
    """Summarize concentrations, keeping the pollutant units from config.yaml."""
    rows = []
    for pollutant in POLLUTANTS:
        values = frame[pollutant].drop_nulls().to_numpy()
        row = {"pollutant": pollutant, "unit": UNITS[pollutant], **_describe(values)}
        row["missing"] = frame.height - row["count"]
        rows.append(row)
    return pl.DataFrame(rows)


def categorical_counts(frame: pl.DataFrame) -> pl.DataFrame:
    """Count rows and shares for the available station, season and heating categories."""
    rows = []
    for column in ("station_id", "station_type", "season", "heating_season"):
        if column not in frame.columns:
            continue
        counts = frame.group_by(column, maintain_order=True).len().sort(column)
        rows.extend({"variable": column, "category": str(row[0]), "count": row[1],
                     "share_pct": 100 * row[1] / frame.height}
                    for row in counts.iter_rows())
    return pl.DataFrame(rows)


def grouped_statistics(frame: pl.DataFrame) -> pl.DataFrame:
    """Summarize pollutant distributions by station, station type, season and heating season."""
    rows = []
    groupings = (("station", "station_id"), ("station_type", "station_type"),
                 ("season", "season"), ("heating_season", "heating_season"))
    for label, column in groupings:
        for value in frame[column].drop_nulls().unique().sort().to_list():
            subset = frame.filter(pl.col(column) == value)
            for pollutant in POLLUTANTS:
                values = subset[pollutant].drop_nulls().to_numpy()
                row = {"grouping": label, "group": str(value), "pollutant": pollutant,
                       "unit": UNITS[pollutant], **_describe(values)}
                row["missing"] = subset.height - row["count"]
                rows.append(row)
    return pl.DataFrame(rows)


def pairwise_correlations(frame: pl.DataFrame) -> pl.DataFrame:
    """Compute pairwise-complete Pearson and Spearman correlations for one data slice."""
    pairs = []
    for i, left in enumerate(POLLUTANTS):
        for right in POLLUTANTS[i + 1:]:
            pair = frame.select(left, right).drop_nulls().to_numpy().astype(float)
            pair = pair[np.isfinite(pair).all(axis=1)]
            variable = len(pair) > 1 and np.ptp(pair, axis=0).min() > 0
            pearson = float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1]) if variable else None
            spearman = float(spearmanr(pair[:, 0], pair[:, 1]).statistic) if variable else None
            pairs.append({"pollutant_a": left, "pollutant_b": right, "complete_pairs": len(pair),
                          "pearson_r": pearson, "spearman_rho": spearman})
    return pl.DataFrame(pairs)


def correlation_matrix(pairs: pl.DataFrame, column: str) -> pl.DataFrame:
    """Build a symmetric correlation matrix from a long pair table."""
    matrix = np.eye(len(POLLUTANTS), dtype=float)
    positions = {name: index for index, name in enumerate(POLLUTANTS)}
    for row in pairs.iter_rows(named=True):
        i, j = positions[row["pollutant_a"]], positions[row["pollutant_b"]]
        value = row[column]
        matrix[i, j] = matrix[j, i] = value if value is not None else np.nan
    return pl.DataFrame({"pollutant": POLLUTANTS,
                         **{name: matrix[:, i].tolist() for i, name in enumerate(POLLUTANTS)}})


def seasonal_correlations(frame: pl.DataFrame) -> pl.DataFrame:
    """Compare pairwise Pearson and Spearman associations separately for each meteorological season."""
    rows = []
    for season in ("winter", "spring", "summer", "autumn"):
        subset = frame.filter(pl.col("season") == season)
        if subset.height:
            rows.extend({"season": season, **row} for row in pairwise_correlations(subset).iter_rows(named=True))
    return pl.DataFrame(rows)


def prepare_sample(source: Path | None = None) -> pl.DataFrame:
    """Load the p4 10% sample and enrich it with metadata used for grouped EDA."""
    path = source or (ROOT / "data" / "gold" / "sample_10pct.parquet")
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise SystemExit(f"Input not found: {path}; run Phase I p4 first.")
    frame = pl.read_parquet(path)
    missing = [p for p in POLLUTANTS if p not in frame.columns]
    if missing:
        raise SystemExit(f"Input schema is missing pollutant columns: {missing}; got {frame.columns}")
    non_numeric = [p for p in POLLUTANTS if not frame.schema[p].is_numeric()]
    if non_numeric:
        raise SystemExit(f"Expected numeric pollutant columns; non-numeric: {non_numeric}")
    if "station_id" not in frame.columns or "ts_local" not in frame.columns:
        raise SystemExit("EDA sample must include station_id and ts_local columns")
    stations = scan("silver", "stations").select("station_id", "station_type").collect()
    frame = frame.join(stations, on="station_id", how="left", validate="m:1")
    if frame["station_type"].null_count():
        raise SystemExit("Station metadata is missing station_type for one or more sample rows")
    months = pl.col("ts_local").dt.month()
    return frame.with_columns(months.is_in(CFG["time"]["heating_months"]).alias("heating_season"))


def run(source: Path | None = None) -> SimpleNamespace:
    """Run EDA on the Phase I p4 sample and save its tables in reports/tables."""
    frame = prepare_sample(source)
    summary = table(summary_statistics(frame), "p2_eda_summary")
    categories = table(categorical_counts(frame), "p2_eda_categorical_counts")
    grouped = table(grouped_statistics(frame), "p2_eda_grouped_statistics")
    pairs = pairwise_correlations(frame)
    pairs = table(pairs.with_columns(pl.col("pearson_r").abs().alias("abs_pearson"))
                  .sort("abs_pearson", descending=True).drop("abs_pearson"), "p2_eda_correlation_comparison")
    pearson = table(correlation_matrix(pairs, "pearson_r"), "p2_eda_pearson_matrix")
    spearman = table(correlation_matrix(pairs, "spearman_rho"), "p2_eda_spearman_matrix")
    seasonal = table(seasonal_correlations(frame), "p2_eda_seasonal_correlations")
    return SimpleNamespace(frame=frame, summary=summary, categories=categories, grouped=grouped,
                           correlations=pairs, pearson_matrix=pearson, spearman_matrix=spearman,
                           seasonal_correlations=seasonal, n_rows=frame.height, n_columns=frame.width)