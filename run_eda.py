"""Standalone entry point for refreshing the EDA section and its outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from figures.second_phase.eda import make  # noqa: E402
from sections.second_phase.eda import render  # noqa: E402
from steps.second_phase.eda import run  # noqa: E402
from utils import write_section  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None,
                        help="Phase I p4 stratified sample parquet")
    args = parser.parse_args()
    result = run(args.input)
    figures = make(result)
    write_section("eda", render(result, figures))
    print(f"EDA complete: {result.n_rows:,} rows; tables in reports/tables and figures in reports/figures.")
    print("Run python run_all.py phase2 to rebuild the integrated reports/report_phase2.md.")


if __name__ == "__main__":
    main()