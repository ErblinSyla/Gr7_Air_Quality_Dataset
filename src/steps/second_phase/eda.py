from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from utils import CFG, NAMES, by_name, scan, table

POLLUTANTS = NAMES
UNITS = by_name("unit")


def _describe(values: np.ndarray) -> dict[str, float | int | None]:
    """Return the descriptive statistics used by the EDA step for one pollutant."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "std": None, "variance": None,
                "min": None, "p05": None, "q1": None, "q3": None, "p95": None, "max": None}
    q05, q1, median, q3, q95 = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"count": int(values.size), "mean": float(np.mean(values)), "median": float(median),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else None,
            "variance": float(np.var(values, ddof=1)) if values.size > 1 else None,
            "min": float(np.min(values)), "p05": float(q05), "q1": float(q1), "q3": float(q3),
            "p95": float(q95), "max": float(np.max(values))}


def summary_statistics(frame: pl.DataFrame) -> pl.DataFrame:
    """Summarize concentrations, keeping the pollutant units from config.yaml."""
    rows = []
    for pollutant in POLLUTANTS:
        values = frame[pollutant].drop_nulls().to_numpy()
        row = {"pollutant": pollutant, "unit": UNITS[pollutant], **_describe(values)}
        row["missing"] = frame[pollutant].null_count()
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


def pearson_correlations(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute pairwise-complete Pearson correlations and return long and square tables."""
    matrix = np.eye(len(POLLUTANTS), dtype=float)
    pairs = []
    for i, left in enumerate(POLLUTANTS):
        for j in range(i + 1, len(POLLUTANTS)):
            right = POLLUTANTS[j]
            pair = frame.select(left, right).drop_nulls().to_numpy().astype(float)
            pair = pair[np.isfinite(pair).all(axis=1)]
            r = float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1]) if len(pair) > 1 and np.ptp(pair, axis=0).min() > 0 else None
            matrix[i, j] = matrix[j, i] = r if r is not None else np.nan
            pairs.append({"pollutant_a": left, "pollutant_b": right,
                          "complete_pairs": len(pair), "pearson_r": r})
    square = pl.DataFrame({"pollutant": POLLUTANTS,
                           **{p: matrix[:, i].tolist() for i, p in enumerate(POLLUTANTS)}})
    long = pl.DataFrame(pairs).sort("pearson_r", descending=True, nulls_last=True)
    return long, square


def prepare_sample(source: Path | None = None) -> pl.DataFrame:
    """Load the p4 10% sample and enrich it with metadata used for grouped EDA."""
    path = source or (Path("data") / "gold" / "sample_10pct.parquet")
    if not path.is_absolute():
        path = Path.cwd() / path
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
    pairs, matrix = pearson_correlations(frame)
    pairs = table(pairs, "p2_eda_pearson_pairs")
    matrix = table(matrix, "p2_eda_pearson_matrix")
    return SimpleNamespace(frame=frame, summary=summary, categories=categories,
                           correlations=pairs, correlation_matrix=matrix, n_rows=frame.height,
                           n_columns=frame.width)