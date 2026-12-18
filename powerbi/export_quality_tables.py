"""Export the Phase-I quality summaries used by the Phase-III Power BI page.

Uses only Python's standard library. The Phase-I CSV summaries are committed
under reports/tables, so this export does not need raw EEA files, Parquet, or
third-party Python packages.

Run from the repository root:
    python powerbi/export_quality_tables.py

Output (generated under the ignored data/ directory):
    data/powerbi/fact_annual_coverage.csv
    data/powerbi/fact_series_completeness.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
OUT = ROOT / "data" / "powerbi"
POLLUTANT_LABELS = {"PM2_5": "PM2.5"}


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        raise FileNotFoundError(f"Required Phase-I output not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_rows(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fact_annual_coverage() -> list[dict[str, object]]:
    """One row per station × pollutant × year; coverage is a 0–1 proportion."""
    columns, source_rows = read_rows(TABLES / "p4_annual_coverage.csv")
    year_columns = [c for c in columns if c not in {"station_id", "pollutant"}]
    rows = []
    for row in source_rows:
        for year in year_columns:
            rows.append({
                "station_id": row["station_id"],
                "pollutant": POLLUTANT_LABELS.get(row["pollutant"], row["pollutant"]),
                "year": int(year),
                "coverage": float(row[year]),
            })
    return sorted(rows, key=lambda r: (r["station_id"], r["pollutant"], r["year"]))


def fact_series_completeness() -> list[dict[str, object]]:
    """One row per station × pollutant with missing-hour totals over the period."""
    columns, source_rows = read_rows(TABLES / "p1_quality_completeness_series.csv")
    rows = []
    for row in source_rows:
        rows.append({
            "station_id": row["station_id"],
            "pollutant": POLLUTANT_LABELS.get(row["pollutant"], row["pollutant"]),
            "rows": int(row["rows"]),
            "expected_hours": int(row["expected_hours"]),
            "hours_without_row": int(row["hours_without_row"]),
            "pct_without_row": float(row["pct_without_row"]),
        })
    return sorted(rows, key=lambda r: (r["station_id"], r["pollutant"]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    coverage = fact_annual_coverage()
    completeness = fact_series_completeness()
    write_rows(
        OUT / "fact_annual_coverage.csv",
        ["station_id", "pollutant", "year", "coverage"],
        coverage,
    )
    write_rows(
        OUT / "fact_series_completeness.csv",
        ["station_id", "pollutant", "rows", "expected_hours", "hours_without_row", "pct_without_row"],
        completeness,
    )
    print(f"fact_annual_coverage: {len(coverage):,} rows")
    print(f"fact_series_completeness: {len(completeness):,} rows")
    print(f"Wrote Power BI quality tables to: {OUT}")


if __name__ == "__main__":
    main()