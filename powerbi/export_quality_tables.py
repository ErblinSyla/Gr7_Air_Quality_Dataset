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