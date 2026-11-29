"""Figures for the Phase II exploratory data analysis."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl

from steps.second_phase.eda import UNITS
from utils import INK, plt, save_figure


def correlation_heatmap(matrix: pl.DataFrame) -> str:
    """Plot the signed pairwise Pearson matrix."""
    pollutants = matrix["pollutant"].to_list()
    values = matrix.select(pollutants).to_numpy()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pollutants)), pollutants, rotation=40, ha="right")
    ax.set_yticks(range(len(pollutants)), pollutants)
    ax.set_title("Pearson correlations between hourly pollutant concentrations")
    for i in range(len(pollutants)):
        for j in range(len(pollutants)):
            value = values[i, j]
            ax.text(j, i, "NA" if not np.isfinite(value) else f"{value:.2f}",
                    ha="center", va="center", fontsize=8, color=INK)
    fig.colorbar(image, ax=ax, label="Pearson r", shrink=0.85)
    fig.tight_layout()
    return save_figure(fig, "p2_eda_pearson_heatmap")


def pollutant_scatter(frame: pl.DataFrame, x: str, y: str, title: str) -> str:
    """Plot a deterministic subset of the complete hourly pairs."""
    points = frame.select(x, y).drop_nulls().filter(pl.col(x).is_finite() & pl.col(y).is_finite())
    if points.height > 8000:
        indices = np.sort(np.random.default_rng(42).choice(points.height, 8000, replace=False))
        points = points[indices]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(points[x].to_numpy(), points[y].to_numpy(), s=8, alpha=0.22, rasterized=True)
    ax.set(xlabel=f"{x} ({UNITS[x]})", ylabel=f"{y} ({UNITS[y]})")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, f"p2_eda_scatter_{x.lower()}_{y.lower()}")


def make(result: SimpleNamespace) -> dict[str, str]:
    """Draw the figures and return Markdown links for the EDA report section."""
    return {
        "correlation": correlation_heatmap(result.correlation_matrix),
        "particulate": pollutant_scatter(result.frame, "PM10", "PM2_5", "PM10 and PM2.5 concentrations"),
        "nitrogen": pollutant_scatter(result.frame, "NO2", "NO", "NO2 and NO concentrations"),
    }