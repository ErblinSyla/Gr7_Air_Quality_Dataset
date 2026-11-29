"""o5 figures: false discoveries on null data, precision vs base rate, the checks on fresh injections and the verdicts
of the real detections."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl

from steps.second_phase.o5_false_discoveries import TYPES, VERDICTS
from utils import CFG, COLORS, INK_2, plt, save_figure

O = CFG["outliers"]

VERDICT_COLOR = dict(zip(VERDICTS, [COLORS[7], COLORS[1], COLORS[0], "#b8b6b0"], strict=True))
TYPE_COLOR = dict(zip(TYPES, [COLORS[1], COLORS[3], COLORS[0], COLORS[6]], strict=True))


def null_data(null: pl.DataFrame) -> str:
    """Flagged days per rule: on simulated data without anomalies (all false) and on the real data."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(null.height)
    ax.barh(y + 0.2, null["null_false_discoveries"] + 0.5, height=0.4, color=COLORS[7],
            label="null data (no anomaly): every flag is false")
    ax.barh(y - 0.2, null["real_discoveries"] + 0.5, height=0.4, color=COLORS[0], label="real data")
    for i, (a, b) in enumerate(zip(null["null_false_discoveries"], null["real_discoveries"], strict=True)):
        ax.text(a + 0.6, i + 0.2, f"{a:,.1f}" if a < 10 else f"{a:,.0f}", va="center", fontsize=8, color=INK_2)
        ax.text(b + 0.6, i - 0.2, f"{b:,}", va="center", fontsize=8, color=INK_2)
    ax.set_xscale("log")
    ax.set_yticks(y, null["rule"])
    ax.invert_yaxis()
    ax.set_xlabel("flagged station-days (log scale)")
    ax.set_title("A rule without a correction for multiple testing finds anomalies even where there are none")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.18))
    return save_figure(fig, "o5_null_data")


def base_rate(base: pl.DataFrame) -> str:
    """Probability that an alarm is a real anomaly as a function of the share of real anomalies (Bayes)."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for t in base["type"].unique(maintain_order=True):
        b = base.filter(pl.col("type") == t)
        ax.plot(100 * b["base_rate"], b["precision"], marker="o", color=TYPE_COLOR[t], label=t)
    for x, label in ((1, "injected in o1–o2"), (100 * O["spike_share"], "injected spikes")):
        ax.axvline(x, color=INK_2, lw=0.8, ls="--")
        ax.text(x * 1.05, 0.03, label, fontsize=8, color=INK_2, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("share of real anomalies in the data (%, log scale)")
    ax.set_ylabel("P(real anomaly | alarm)")
    ax.set_ylim(0, 1)
    ax.set_title("Base-rate fallacy: the rarer the anomalies, the more alarms are false")
    ax.legend()
    return save_figure(fig, "o5_base_rate")


def checks(r: SimpleNamespace) -> str:
    """Precision and recall of every check on the fresh injections; arrow from the detector alone to the chosen check."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    tables = {"point": r.point_checks, "contextual": r.contextual_checks, "spike": r.spike_checks,
              "stuck sensor": r.stuck_checks}
    for ax, (t, ev) in zip(axes, tables.items(), strict=True):
        f = ev.filter(pl.col("set") == "fresh")
        ax.scatter(f["recall"], f["precision"], color="#b8b6b0", s=22, zorder=2)
        base = f.filter(pl.col("check").str.starts_with("none")).row(0, named=True)
        best = f.filter(pl.col("check") == r.chosen[t]).row(0, named=True)
        ax.scatter([base["recall"]], [base["precision"]], color=INK_2, s=40, zorder=3, label="detector alone")
        ax.scatter([best["recall"]], [best["precision"]], color=TYPE_COLOR[t], s=55, zorder=3, label="chosen check")
        if best["check"] != base["check"]:
            ax.annotate("", (best["recall"], best["precision"]), (base["recall"], base["precision"]),
                        arrowprops={"arrowstyle": "->", "color": TYPE_COLOR[t]})
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("precision")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Removing false discoveries: precision and recall of every check on fresh injections", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "o5_checks")


def verdicts(v: pl.DataFrame) -> str:
    """Verdict of the real detections of every type (share of the detections)."""
    cols = [c for c in VERDICTS if c in v.columns]
    total = v.select(pl.sum_horizontal(cols)).to_series().to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3))
    left = np.zeros(v.height)
    for c in cols:
        share = v[c].to_numpy() / total
        ax.barh(v["type"], share, left=left, color=VERDICT_COLOR[c], label=c)
        for i, s in enumerate(share):
            if s > 0.06:
                ax.text(left[i] + s / 2, i, f"{100 * s:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += share
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the detections")
    ax.set_title("Verdict of the real detections")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    return save_figure(fig, "o5_verdicts")


def make(r: SimpleNamespace) -> dict[str, str]:
    """Draw every figure of o5 and return the Markdown image links for the report section."""
    return {"null": null_data(r.null), "base": base_rate(r.base), "checks": checks(r), "verdicts": verdicts(r.verdicts)}
