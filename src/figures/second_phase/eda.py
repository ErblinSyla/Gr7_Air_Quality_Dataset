"""Figures for the Phase II exploratory data analysis."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl

from steps.second_phase.eda import UNITS
from utils import INK, plt, save_figure


def correlation_heatmaps(pearson: pl.DataFrame, spearman: pl.DataFrame) -> str:
    """Compare signed Pearson and Spearman matrices on the same color scale."""
    pollutants = pearson["pollutant"].to_list()
    pearson_values = pearson.select(pollutants).to_numpy()
    spearman_values = spearman.select(pollutants).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), constrained_layout=True)
    for ax, values, title in zip(axes, (pearson_values, spearman_values),
                                 ("Pearson r", "Spearman rho"), strict=True):
        image = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(pollutants)), pollutants, rotation=40, ha="right")
        ax.set_yticks(range(len(pollutants)), pollutants)
        ax.set_title(title)
        for i in range(len(pollutants)):
            for j in range(len(pollutants)):
                value = values[i, j]
                ax.text(j, i, "NA" if not np.isfinite(value) else f"{value:.2f}",
                        ha="center", va="center", fontsize=8, color=INK)
    fig.colorbar(image, ax=axes, label="Correlation", shrink=0.85)
    fig.suptitle("Linear and rank correlations between hourly pollutant concentrations",
                 fontweight="bold")
    return save_figure(fig, "p2_eda_correlation_comparison")


def seasonal_ozone_correlations(correlations: pl.DataFrame) -> str:
    """Show how the O3–NO2 and O3–NO rank/linear associations vary by season."""
    seasons = ["winter", "spring", "summer", "autumn"]
    pairs = [("O3", "NO2"), ("O3", "NO")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (left, right) in zip(axes, pairs, strict=True):
        rows = correlations.filter((pl.col("pollutant_a") == left) & (pl.col("pollutant_b") == right))
        rows = rows.sort(pl.col("season").replace_strict({s: i for i, s in enumerate(seasons)}))
        ax.plot(rows["season"].to_list(), rows["pearson_r"].to_list(), marker="o", lw=2, label="Pearson")
        ax.plot(rows["season"].to_list(), rows["spearman_rho"].to_list(), marker="s", lw=2, label="Spearman")
        ax.axhline(0, color=INK, lw=0.7, alpha=0.6)
        ax.set_title(f"{left} vs {right}")
        ax.set_ylabel("Correlation")
        ax.set_ylim(-1, 1)
        ax.legend()
    fig.suptitle("Ozone associations vary by season", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "p2_eda_ozone_seasonal_correlations")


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


def pollutant_distributions(frame: pl.DataFrame) -> str:
    """Show right-tailed concentration distributions on a log1p scale."""
    from steps.second_phase.eda import POLLUTANTS, UNITS

    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, pollutant in zip(axes.flat, POLLUTANTS, strict=True):
        values = frame[pollutant].drop_nulls().to_numpy().astype(float)
        values = values[np.isfinite(values)]
        if np.any(values < 0):
            raise ValueError(f"Cannot plot log1p distribution for negative {pollutant} values")
        ax.hist(np.log1p(values), bins=35, color="#2a78d6", alpha=0.85)
        ax.set_title(pollutant)
        ax.set_xlabel(f"log(1 + concentration in {UNITS[pollutant]})")
        ax.set_ylabel("hours")
    fig.suptitle("Hourly pollutant distributions (log1p scale)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "p2_eda_distributions")


def seasonal_boxplots(frame: pl.DataFrame) -> str:
    """Compare log1p concentrations across seasons for four commonly discussed pollutants."""
    from steps.second_phase.eda import UNITS

    pollutants = ["PM2_5", "PM10", "NO2", "O3"]
    seasons = [s for s in ("winter", "spring", "summer", "autumn") if s in frame["season"].unique().to_list()]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, pollutant in zip(axes.flat, pollutants, strict=True):
        groups = []
        for season in seasons:
            values = frame.filter(pl.col("season") == season)[pollutant].drop_nulls().to_numpy().astype(float)
            values = values[np.isfinite(values)]
            if np.any(values < 0):
                raise ValueError(f"Cannot plot log1p distribution for negative {pollutant} values")
            groups.append(np.log1p(values))
        ax.boxplot(groups, tick_labels=seasons, showfliers=False)
        ax.set_title(pollutant)
        ax.set_ylabel(f"log(1 + concentration in {UNITS[pollutant]})")
    fig.suptitle("Seasonal concentration distributions (log1p scale; outliers hidden)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "p2_eda_seasonal_boxplots")


def make(result: SimpleNamespace) -> dict[str, str]:
    """Draw the figures and return Markdown links for the EDA report section."""
    return {
        "correlation": correlation_heatmaps(result.pearson_matrix, result.spearman_matrix),
        "particulate": pollutant_scatter(result.frame, "PM10", "PM2_5", "PM10 and PM2.5 concentrations"),
        "nitrogen": pollutant_scatter(result.frame, "NO2", "NO", "NO2 and NO concentrations"),
        "distributions": pollutant_distributions(result.frame),
        "seasonal_boxplots": seasonal_boxplots(result.frame),
        "seasonal_correlations": seasonal_ozone_correlations(result.seasonal_correlations),
    }
