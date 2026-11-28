"""o5 – Avoiding false discoveries: which of the anomalies found in o1–o3 are not real anomalies, and removing them.

Every detection is a decision about one object (a station-day, an hour, a run of hours): "this object is not normal".
Seen as a statistical test (H0: the object is normal), a false discovery is a type I error – a normal object that is
flagged. Because tens of thousands of objects are tested, false discoveries are unavoidable without a correction
(multiple testing), and because real anomalies are rare, they can be the majority of all alarms (base-rate fallacy).

The step
1. shows the problem: the rules of o1–o3 on simulated data that contains no anomaly at all (null data), the
   probability that an alarm is real as a function of the share of real anomalies (Bayes), and how optimistic the
   F1 of a setting is when it is measured on the same injections on which it was chosen (fresh injections);
2. checks every detection with evidence that is independent of the detector and evaluates every check with injected
   anomalies (chosen on the seeds of o1–o3, reported on fresh seeds):
   - point and contextual anomalies: statistical significance (p-value of the robust Mahalanobis distance of the
     log values, with the Bonferroni correction for multiple testing – the idea of Grubbs' test) and stability
     (flagged again in repeated simple random samples without replacement);
   - spikes: corroboration by another analyzer of the same station in the same hour (then it is a real short event,
     not a sensor fault);
   - stuck sensors: the flat line must also exist in the raw signal, and it must be longer than chance runs of equal
     values allow (geometric null model, Bonferroni);
3. removes the false discoveries from the catalogue of o4 and gives every confirmed anomaly its likely cause (lecture:
   measurement error, real event of a different mechanism, or undetermined). Stored in
   data/gold/anomaly_catalogue_verified.parquet and data/gold/anomalies_temporal_verified.parquet; no measured value
   is changed.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy import stats
from sklearn.covariance import MinCovDet

from steps.second_phase import o1_point_anomalies as o1
from steps.second_phase import o2_contextual_anomalies as o2
from steps.second_phase import o3_collective_anomalies as o3
from steps.second_phase.common import (
    FEATURES,
    O,
    event_metrics,
    flag,
    load_station_days,
    precision_recall_f1,
    standardize,
)
from utils import CFG, TABLES, scan, table, write

FD = CFG["false_discoveries"]
P = O["threshold_percentile"]
A = FD["alpha_main"]
Q = FD["fdr_q"]
SERIES = o3.SERIES
HOUR = timedelta(hours=1)
DAY = ["station_id", "date"]
# Pollutants measured by the same instrument cannot confirm each other: NO, NO2 and NOx come from one
# chemiluminescence analyzer, PM10 and PM2.5 usually from one particle monitor.
ANALYZER = {"NO": "NOx", "NO2": "NOx", "NOx": "NOx", "PM10": "PM", "PM2_5": "PM", "SO2": "SO2", "CO": "CO", "O3": "O3"}
SETS = {"selection": O["eval_seeds"], "fresh": FD["fresh_seeds"]}
TYPES = ["point", "contextual", "spike", "stuck sensor"]
VERDICTS = ["false discovery", "measurement error", "real event", "undetermined"]


# ---------------------------------------------------------------- statistics ---------------------------------------

def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini–Hochberg procedure (used only as a comparison on the null data): which of m tests are discoveries
    when at most a share q of the discoveries may be false (false discovery rate, FDR).

    The p-values are sorted, p(1) ≤ … ≤ p(m); k is the largest rank with p(k) ≤ k/m · q, and the tests with the k
    smallest p-values are discoveries. Unlike Bonferroni (every p < α/m, which controls the chance of even one false
    discovery) the limit grows with the rank, so it keeps much more power when there are many real effects."""
    m = len(p)
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m + 1)
    below = p[order] <= ranks / m * q
    k = int(ranks[below].max()) if below.any() else 0
    out = np.zeros(m, bool)
    out[order[:k]] = True
    return out


def bonferroni(p: np.ndarray, alpha: float) -> np.ndarray:
    """Bonferroni correction: a test is a discovery only if p < α/m, so the probability of at least one false
    discovery among m tests (family-wise error rate) stays ≤ α. Grubbs' test of the lecture does the same with
    α/(2N) for the N values of a sample."""
    return p < alpha / len(p)


def mahalanobis_p(v: np.ndarray) -> np.ndarray:
    """p-value of every row under a multivariate Gaussian model of the normal data (lecture, week VII).

    The squared Mahalanobis distance to the robust centre (Minimum Covariance Determinant, not pulled by the outliers
    themselves) follows a χ² distribution with d degrees of freedom when the row is normal; the p-value is the
    probability of an even larger distance under H0."""
    d2 = MinCovDet(random_state=O["seed"]).fit(v).mahalanobis(v)
    return stats.chi2.sf(d2, v.shape[1])


def fbeta(precision: float, recall: float, beta: float = FD["beta"]) -> float:
    """F-beta, the F1 of the exercises with a weight: (1 + β²) · P · R / (β² · P + R). β = 1 gives F1; with β = 0.5
    precision counts more than recall, because the goal of this step is to remove false discoveries."""
    b2 = beta**2
    return (1 + b2) * precision * recall / (b2 * precision + recall) if precision + recall else 0.0


def precision_at_base_rate(tpr: float, fpr: float, prior: float) -> float:
    """Bayes' theorem: P(anomaly | alarm) = TPR · π / (TPR · π + FPR · (1 − π)), π = share of real anomalies.

    With rare anomalies even a small false positive rate produces more false than true alarms (base-rate fallacy)."""
    return tpr * prior / (tpr * prior + fpr * (1 - prior))


def day_scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Precision, recall, F1, F0.5, false positive rate and the number of false discoveries of a 0/1 decision."""
    m = precision_recall_f1(actual, predicted)
    fp = int((predicted & ~actual).sum())
    return {**m, "fbeta": fbeta(m["precision"], m["recall"]), "fpr": fp / (~actual).sum(),
            "flagged": int(predicted.sum()), "false_discoveries": fp}


def event_scores(event: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """The same for anomalies that last several hours (precision on hours, recall on events, as in o3)."""
    m = event_metrics(event, predicted)
    fp = int((predicted & (event == 0)).sum())
    return {**m, "fbeta": fbeta(m["precision"], m["recall"]), "fpr": fp / (event == 0).sum(),
            "flagged": int(predicted.sum()), "false_discoveries": fp}


def stability(flag_subsample: Callable[[np.ndarray], np.ndarray], n: int, seed: int) -> np.ndarray:
    """Share of `subsamples` repeated samples in which an object is flagged again by the same detector and threshold.

    Every sample is a simple random sample without replacement (SRSWOR, lecture weeks III and V) of `subsample_frac`
    of the objects; the detector runs on the sample alone. A real anomaly stays anomalous when a fifth of the other objects is left out; a day that lies just above the
    threshold, or whose low density depends on a few neighbours, appears and disappears – a fragile, likely false
    discovery."""
    rng = np.random.default_rng(seed)
    hits, seen = np.zeros(n), np.zeros(n)
    size = round(FD["subsample_frac"] * n)
    for _ in range(FD["subsamples"]):
        idx = np.sort(rng.choice(n, size, replace=False))
        hits[idx] += flag_subsample(idx)
        seen[idx] += 1
    return hits / np.maximum(seen, 1)


def summarize(ev: pl.DataFrame, key: list[str]) -> pl.DataFrame:
    """Mean of every measure over the seeds of a set (selection or fresh)."""
    measures = ["precision", "recall", "f1", "fbeta", "fpr", "flagged", "false_discoveries"]
    return ev.group_by("set", *key, maintain_order=True).agg(pl.col(measures).mean())


def choose(summary: pl.DataFrame, key: str) -> str:
    """The check with the highest F0.5 on the selection seeds (on a tie the first, i.e. the simpler one).

    With F1 no check of the point anomalies would ever be chosen: every removed detection also loses a few true
    anomalies, and F1 weighs a lost true anomaly as much as a removed false one."""
    sel = summary.filter(pl.col("set") == "selection")
    return sel.sort(pl.col("fbeta").round(6), descending=True, maintain_order=True)[key][0]


# ---------------------------------------------------------------- 1. the problem -----------------------------------

def null_data(x: np.ndarray, k: int) -> pl.DataFrame:
    """The decision rules on data without any anomaly: every flagged day is a false discovery by construction.

    `null_replicates` data sets of the same size are drawn from a multivariate Gaussian with the robust covariance of
    the standardized log values of the real station-days (the "normal" behaviour). The same rules run on the real
    log values for comparison."""
    v_real = standardize(np.log1p(x))
    cov = MinCovDet(random_state=O["seed"]).fit(v_real).covariance_
    rng = np.random.default_rng(O["seed"])
    n = len(x)

    def rules(v: np.ndarray) -> dict[str, int]:
        p = mahalanobis_p(v)
        return {f"{P:g}th percentile of the LOF score (rule of o1–o2)": flag(o1.lof_score(v, k), P).sum(),
                "|z| > 3 for any pollutant (static threshold)": (np.abs(standardize(v)) > 3).any(axis=1).sum(),
                "χ² test, α = 0.01 per day, no correction": (p < 0.01).sum(),
                f"χ² test, Bonferroni α = {A:g}/N": bonferroni(p, A).sum(),
                f"χ² test, Benjamini–Hochberg q = {Q:g}": benjamini_hochberg(p, Q).sum()}

    null = [rules(rng.multivariate_normal(np.zeros(x.shape[1]), cov, n)) for _ in range(FD["null_replicates"])]
    real = rules(v_real)
    return pl.DataFrame([{"rule": r, "null_false_discoveries": float(np.mean([s[r] for s in null])),
                          "null_max": int(max(s[r] for s in null)), "null_pct": 100 * float(np.mean([s[r] for s in null])) / n,
                          "real_discoveries": int(real[r]), "real_pct": 100 * real[r] / n} for r in real])


def pearson_sk2(v: np.ndarray) -> np.ndarray:
    """Pearson's coefficient of skewness with the median (lecture week X): SK2 = 3 · (mean − median) / sd, per column."""
    return 3 * (v.mean(axis=0) - np.median(v, axis=0)) / v.std(axis=0, ddof=1)


def skewness(x: np.ndarray) -> pl.DataFrame:
    """SK2 of every pollutant of the station-days before and after the log transform log(1 + x).

    The χ² p-values assume a (multivariate) Gaussian; a right-skewed pollutant (SK2 > 0, long tail of high values)
    makes high but normal days look extreme. The log transform of the lecture brings SK2 close to 0."""
    return pl.DataFrame({"pollutant": FEATURES, "sk2_values": pearson_sk2(x), "sk2_log_values": pearson_sk2(np.log1p(x))})


def lof_k_fresh(x: np.ndarray) -> pl.DataFrame:
    """Winner's curse: F1 of every n_neighbors of LOF on the selection seeds (o1) and on fresh injections.

    o1 chose the best of many settings on the same three injections on which it reported the F1; the best of many
    noisy estimates is usually too high. Fresh injections give an honest estimate and show whether the choice holds."""
    rows = []
    for seed in FD["fresh_seeds"]:
        xe, actual, _ = o1.inject_anomalies(x, seed)
        z = standardize(xe)
        rows += [{"param": float(k), **day_scores(actual, flag(o1.lof_score(z, k), P))} for k in O["lof_k"]]
    fresh = pl.DataFrame(rows).group_by("param", maintain_order=True).agg(pl.col("f1").mean().alias("f1_fresh"))
    sel = pl.read_csv(TABLES / "o1_lof_evaluation.csv").select("param", pl.col("f1").alias("f1_selection"))
    return (sel.join(fresh, on="param").with_columns((pl.col("f1_fresh") - pl.col("f1_selection")).alias("difference"),
                                                    pl.col("f1_selection").rank("ordinal", descending=True).alias("rank_selection"),
                                                    pl.col("f1_fresh").rank("ordinal", descending=True).alias("rank_fresh"))
            .sort("param"))


# ---------------------------------------------------------------- 2a. point and contextual anomalies ---------------

def day_checks(p: np.ndarray, stab: np.ndarray) -> dict[str, np.ndarray]:
    """The checks of a flagged station-day: True = the detection is kept."""
    s0 = FD["stability_min"][0]
    out = {"none (detector alone)": np.ones(len(p), bool)}
    out |= {f"stable ≥ {s:g}": stab >= s for s in FD["stability_min"]}
    out |= {f"significant, Bonferroni α = {a:g}": bonferroni(p, a) for a in FD["alpha"]}
    out[f"significant (α = {A:g}) and stable ≥ {s0:g}"] = (out[f"significant, Bonferroni α = {A:g}"]
                                                          & out[f"stable ≥ {s0:g}"])
    return out


def point_evidence(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flags of the chosen point detector (LOF, n_neighbors = k, 99th percentile), p-values of the robust Mahalanobis
    distance of the log values (log because the pollutants are right-skewed, lecture week X) and stability."""
    flagged = flag(o1.lof_score(standardize(x), k), P)
    p = mahalanobis_p(standardize(np.log1p(x)))
    stab = stability(lambda idx: flag(o1.lof_score(standardize(x[idx]), k), P), len(x), seed)
    return flagged, p, stab


def contextual_evidence(days: pl.DataFrame, best: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same for the chosen contextual detector; the p-value is computed on the context residuals."""
    ctx, method, k = best["context"], best["method"], int(best["param"])
    flagged = flag(o2.contextual_score(days, ctx, method, k), P)
    p = mahalanobis_p(o2.residuals(days, ctx))
    stab = stability(lambda idx: flag(o2.contextual_score(days[idx], ctx, method, k), P), days.height, seed)
    return flagged, p, stab


def evaluate_days(inject: Callable, evidence: Callable) -> pl.DataFrame:
    """Every check on the injections of the selection seeds and of the fresh seeds."""
    rows = []
    for name, seeds in SETS.items():
        for seed in seeds:
            data, actual, _ = inject(seed)
            flagged, p, stab = evidence(data, seed)
            rows += [{"set": name, "seed": seed, "check": c, **day_scores(actual, flagged & keep)}
                     for c, keep in day_checks(p, stab).items()]
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- 2b. spikes -----------------------------------------

def corroboration(h: pl.DataFrame, score: np.ndarray, alarms: np.ndarray) -> np.ndarray:
    """For every alarm hour, the largest spike score of another analyzer at the same station in the same hour
    (−inf when no other analyzer measured). A plume from a chimney, a fire or traffic raises several pollutants that
    are measured by different instruments; a fault of one analyzer does not."""
    x = h.select("station_id", "ts_utc", pl.col("pollutant").replace_strict(ANALYZER).alias("analyzer"),
                 pl.Series("s", score))
    per = x.group_by("station_id", "ts_utc", "analyzer").agg(pl.col("s").max())
    a = x.with_row_index("i").filter(pl.Series(alarms))
    other = (a.join(per, on=["station_id", "ts_utc"], suffix="_other")
             .filter(pl.col("analyzer") != pl.col("analyzer_other"))
             .group_by("i").agg(pl.col("s_other").max().alias("other")))
    return (a.join(other, on="i", how="left").sort("i")["other"].fill_null(-np.inf).to_numpy())


def spike_checks(alarms: np.ndarray, other: np.ndarray) -> dict[str, np.ndarray]:
    """True = the alarm stays a sensor fault (not corroborated by another analyzer above t)."""
    out = {"none (detector alone)": np.ones(len(alarms), bool)}
    for t in FD["corroboration_t"]:
        keep = np.ones(len(alarms), bool)
        keep[np.flatnonzero(alarms)[other > t]] = False
        out[f"not corroborated (other analyzer ≤ {t:g})"] = keep
    return out


def evaluate_spikes(h: pl.DataFrame, t_alarm: float) -> pl.DataFrame:
    """Corroboration check on injected spikes (a fault of one analyzer, so it is not corroborated by construction)."""
    rows = []
    for name, seeds in SETS.items():
        for seed in seeds:
            data, event = o3.inject_spikes(h, seed)
            score = o3.spike_score(data)
            alarms = score > t_alarm
            other = corroboration(data, score, alarms)
            rows += [{"set": name, "seed": seed, "check": c, **event_scores(event, alarms & keep)}
                     for c, keep in spike_checks(alarms, other).items()]
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- 2c. stuck sensors ---------------------------------

def load_hourly_raw() -> pl.DataFrame:
    """The hourly series of o3 (measured values that passed the cleaning) with the raw value before the cleaning."""
    return (scan("gold", "hourly_long").filter((pl.col("status") == "ok") & pl.col("value").is_not_null())
            .select(pl.col("station_id").cast(pl.String), pl.col("pollutant").cast(pl.String), "ts_utc",
                    pl.col("clean_action").cast(pl.String), pl.col("value").alias("v"), "value_raw")
            .sort(*SERIES, "ts_utc").collect())


def stuck_evidence(h: pl.DataFrame, min_len: int) -> pl.DataFrame:
    """Per hour: the flag of the stuck detector of o3, and two checks of its run of equal values.

    - raw_constant: the raw values of the run are equal too. If they vary, the flat line was created by the cleaning
      of phase I (e.g. small negative readings set to 0) and the analyzer was not frozen.
    - p_run: probability of such a run by chance. Under H0 two consecutive hours are equal independently with the
      probability q of the series (coarse resolution, quiet periods), so a run of L equal values has probability
      q^(L−1). Among millions of runs some long ones appear by chance, so a run is significant only if
      p < α/m over all m runs (Bonferroni).
    """
    next_hour = (pl.col("ts_utc").shift(-1) - pl.col("ts_utc")) == HOUR
    new_run = (pl.col("v") != pl.col("v").shift(1)) | (pl.col("ts_utc") - pl.col("ts_utc").shift(1) != HOUR)
    x = h.with_columns(next_hour.over(SERIES).fill_null(False).alias("_has_next"),
                       ((pl.col("v") == pl.col("v").shift(-1)) & next_hour).over(SERIES).fill_null(False).alias("_same"),
                       new_run.fill_null(True).cum_sum().over(SERIES).alias("_run"),
                       pl.Series("stuck", o3.run_length(h) >= min_len))
    x = x.with_columns((pl.col("_same").sum() / pl.col("_has_next").sum()).over(SERIES).alias("q"),
                       pl.len().over(*SERIES, "_run").alias("run_len"),
                       (pl.col("value_raw").n_unique().over(*SERIES, "_run") == 1).alias("raw_constant"))
    x = x.with_columns((pl.col("q") ** (pl.col("run_len") - 1)).alias("p_run"))
    runs = x.group_by(*SERIES, "_run").agg(pl.col("p_run").first())
    runs = runs.with_columns(pl.Series("significant", bonferroni(runs["p_run"].to_numpy(), A)))
    return x.join(runs.select(*SERIES, "_run", "significant"), on=[*SERIES, "_run"], how="left", maintain_order="left")


def stuck_checks(e: pl.DataFrame) -> dict[str, np.ndarray]:
    """True = the stuck alarm is kept.

    The chance test (`significant`) is not a check: with Bonferroni over millions of runs a single 4-hour run can never
    be significant in a series with coarse values, although such runs occur many times more often than chance allows
    (`chance_runs`). It is reported as an explanation only."""
    return {"none (detector alone)": np.ones(e.height, bool), "raw signal also constant": e["raw_constant"].to_numpy()}


def evaluate_stuck(h: pl.DataFrame, min_len: int) -> pl.DataFrame:
    """The checks on injected frozen runs; a frozen analyzer freezes the raw signal, so the raw value of the injected
    hours is set to the frozen value as well."""
    rows = []
    for name, seeds in SETS.items():
        for seed in seeds:
            data, event = o3.inject_stuck(h, seed)
            data = data.with_columns(pl.when(pl.Series(event > 0)).then(pl.col("v")).otherwise(pl.col("value_raw"))
                                     .alias("value_raw"))
            e = stuck_evidence(data, min_len)
            alarms = e["stuck"].to_numpy()
            rows += [{"set": name, "seed": seed, "check": c, **event_scores(event, alarms & keep)}
                     for c, keep in stuck_checks(e).items()]
    return pl.DataFrame(rows)


def chance_runs(e: pl.DataFrame, min_len: int) -> pl.DataFrame:
    """Expected number of runs ≥ L equal values by chance (geometric null) vs the observed flagged runs, per pollutant.

    Expected per series: (number of hours) · (1 − q) · q^(L − 1), i.e. the number of run starts times the probability
    that a run is at least L long."""
    series = (e.group_by(*SERIES).agg(pl.len().alias("hours"), pl.col("q").first())
              .with_columns((pl.col("hours") * (1 - pl.col("q")) * pl.col("q") ** (min_len - 1)).alias("expected")))
    runs = (e.filter("stuck").group_by(*SERIES, "_run")
            .agg(pl.col("v").first(), pl.col("raw_constant").first(), pl.col("significant").first()))
    observed = runs.group_by("pollutant").agg(pl.len().alias("flagged_runs"),
                                              (pl.col("v") == 0).sum().alias("runs_of_zero"),
                                              (~pl.col("raw_constant")).sum().alias("raw_varies"),
                                              pl.col("significant").sum().alias("significant"))
    return (series.group_by("pollutant").agg(pl.col("expected").sum().alias("expected_by_chance"))
            .join(observed, on="pollutant", how="left").fill_null(0).sort("pollutant"))


# ---------------------------------------------------------------- 3. verified catalogue ----------------------------

def verify_days(flags: pl.DataFrame, p: np.ndarray, stab: np.ndarray, check: str, kind: str) -> pl.DataFrame:
    """Verdict of every flagged station-day of one type (point or contextual).

    Not confirmed by the chosen check → false discovery (natural variation: a normal day in the tail of the data).
    Confirmed → measurement error if PM2.5 exceeds PM10 beyond the tolerance of phase I (physically impossible), else
    undetermined for now (the regional and repeated patterns are added in `catalogue`)."""
    tol = CFG["quality"]["pm_tolerance"]
    keep = day_checks(p, stab)[check]
    impossible = (pl.col("PM2_5") - pl.col("PM10")) > pl.max_horizontal(pl.lit(tol["abs"]), tol["rel"] * pl.col("PM10"))
    out = flags.with_columns(pl.Series(f"p_{kind}", p), pl.Series(f"stability_{kind}", stab),
                             pl.Series(f"{kind}_confirmed", keep))
    out = out.filter(pl.col(f"{kind}_anomaly"))
    return out.with_columns(
        pl.when(~pl.col(f"{kind}_confirmed")).then(pl.lit("false discovery"))
        .when(impossible).then(pl.lit("measurement error")).otherwise(pl.lit("undetermined")).alias(f"{kind}_verdict"),
        pl.when(~pl.col(f"{kind}_confirmed")).then(pl.lit(f"{kind}: not confirmed ({check})"))
        .when(impossible).then(pl.lit(f"{kind}: PM2.5 > PM10")).otherwise(pl.lit(None, pl.String))
        .alias(f"{kind}_reason"))


def patterns(point: pl.DataFrame, context: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Causes that follow from several detections together.

    A point anomaly at ≥ `regional_min_stations` stations on the same date is a real regional event (dust, smog: a
    different mechanism, lecture week VI). The stations are counted among *all* flagged days, before the checks remove
    anything: the agreement of several independent stations is evidence of its own (by chance such a date is expected
    less than once in the whole period, see `regional_chance`), so it overrides the check of the single day. A
    confirmed contextual anomaly that repeats (≥ 3 days of the same station, pollutant and month in the same
    direction) points to an instrument problem; without the instrument log it stays undetermined, with this reason."""
    regional = (point.group_by("date").len("stations")
                .filter(pl.col("stations") >= FD["regional_min_stations"]).select("date"))
    in_regional = pl.col("date").is_in(regional["date"].to_list())
    point = point.with_columns(
        pl.when(in_regional & (pl.col("point_verdict") != "measurement error")).then(pl.lit("real event"))
        .otherwise(pl.col("point_verdict")).alias("point_verdict"),
        (pl.col("point_confirmed") | in_regional).alias("point_confirmed"))
    point = point.with_columns(pl.when(pl.col("point_verdict") == "real event")
                               .then(pl.lit("point: regional episode")).otherwise(pl.col("point_reason"))
                               .alias("point_reason"))
    month = pl.col("date").dt.strftime("%Y-%m")
    low = pl.col("value") < pl.col("usual_value")
    repeated = pl.len().over(pl.col("station_id"), pl.col("context_driver"), month, low).alias("_rep")
    context = context.with_columns(pl.when(pl.col("contextual_confirmed")).then(repeated).otherwise(0).alias("_rep"))
    context = context.with_columns(
        pl.when((pl.col("contextual_verdict") == "undetermined") & (pl.col("_rep") >= 3))
        .then(pl.lit("contextual: repeated in the month (suspected instrument problem)"))
        .otherwise(pl.col("contextual_reason")).alias("contextual_reason")).drop("_rep")
    return point, context


def regional_chance(days: pl.DataFrame, point_days: int) -> pl.DataFrame:
    """How many dates with ≥ `regional_min_stations` flagged stations are expected by chance, and how many there are.

    If the detector flagged a share p of all station-days at random, the number of flagged stations on a date with n
    measuring stations would be binomial(n, p); summing P(X ≥ m) over all dates gives the expected number of
    "regional" dates by chance. The same with a window of ±1 day (a station counts if it is flagged on any of 3 days,
    probability 1 − (1 − p)³) shows why the rule uses the single date."""
    m = FD["regional_min_stations"]
    p = point_days / days.height
    n = days.group_by("date").len("n")["n"].to_numpy()
    rows = []
    for name, share in (("same date", p), ("window of ±1 day", 1 - (1 - p) ** 3)):
        rows.append({"rule": f"≥ {m} stations, {name}", "share_flagged": share,
                     "expected_dates_by_chance": float(stats.binom.sf(m - 1, n, share).sum())})
    return pl.DataFrame(rows)


def catalogue(point: pl.DataFrame, context: pl.DataFrame, hourly: pl.DataFrame) -> pl.DataFrame:
    """One row per station-day with at least one detection (the catalogue of o4) and the verdict of the day.

    The verdict of the day is the most serious verdict of its detections: measurement error > real event >
    undetermined > false discovery (only if every detection of the day is false, the day is removed)."""
    hours = (hourly.with_columns(pl.col("ts_utc").dt.convert_time_zone(CFG["time"]["local_tz"]).dt.date().alias("date"))
             .group_by(DAY).agg(pl.col("spike").any(), pl.col("stuck").any().alias("stuck sensor"),
                                pl.col("spike_verdict").drop_nulls().unique().alias("_sv"),
                                pl.col("stuck_verdict").drop_nulls().unique().alias("_tv"),
                                pl.col("reason").drop_nulls().unique().sort().alias("_hr")))
    p = point.select(*DAY, pl.lit(True).alias("point"), "point_verdict", "point_reason", "p_point", "stability_point")
    c = context.select(*DAY, pl.lit(True).alias("contextual"), "contextual_verdict", "contextual_reason",
                       "p_contextual", "stability_contextual")
    cat = p.join(c, on=DAY, how="full", coalesce=True).join(hours, on=DAY, how="full", coalesce=True)
    verdicts = pl.concat_list(pl.col("point_verdict"), pl.col("contextual_verdict"), pl.col("_sv"), pl.col("_tv"))
    reasons = pl.concat_list(pl.col("point_reason"), pl.col("contextual_reason"), pl.col("_hr"))
    rank = {v: i for i, v in enumerate(["measurement error", "real event", "undetermined", "false discovery"])}
    cat = cat.with_columns(pl.col(TYPES).fill_null(False), pl.col("_sv", "_tv", "_hr").fill_null([]))
    cat = cat.with_columns(verdicts.list.drop_nulls().alias("_all"), reasons.list.drop_nulls().list.join("; ")
                           .alias("reason"))
    cat = cat.with_columns(pl.col("_all").list.eval(pl.element().replace_strict(rank, return_dtype=pl.Int8)).list.min()
                           .replace_strict({i: v for v, i in rank.items()}).alias("verdict"))
    confirmed = {"point": pl.col("point_verdict") != "false discovery",
                 "contextual": pl.col("contextual_verdict") != "false discovery",
                 "spike": pl.col("_sv").list.eval(pl.element() != "false discovery").list.any(),
                 "stuck sensor": pl.col("_tv").list.eval(pl.element() != "false discovery").list.any()}
    cat = cat.with_columns(*[(pl.col(t) & e.fill_null(False)).alias(f"{t} confirmed") for t, e in confirmed.items()])
    return (cat.with_columns((pl.col("verdict") == "false discovery").alias("removed"),
                             pl.col("date").dt.year().alias("year"))
            .drop("_sv", "_tv", "_hr", "_all").sort(*DAY))


def verify_hourly(h: pl.DataFrame, t_alarm: float, t_corr: float | None, stuck: pl.DataFrame,
                  stuck_check: str) -> pl.DataFrame:
    """Verdict of every hourly alarm of o3 (spike or stuck).

    Spike: corroborated by another analyzer → real event (a real short peak, not a fault of the analyzer); else
    undetermined – a possible fault, but a real plume can also reach only one analyzer (e.g. SO2 near industry).
    Stuck: not confirmed by the chosen check → false discovery; else measurement error (the raw signal proves it)."""
    score = o3.spike_score(h)
    alarms = score > t_alarm
    other = np.full(len(alarms), -np.inf)
    other[alarms] = corroboration(h, score, alarms)
    keep_stuck = stuck_checks(stuck)[stuck_check]
    x = h.with_columns(pl.Series("spike_score", score), pl.Series("spike", alarms),
                       pl.Series("other_analyzer_score", other),
                       *[stuck[c] for c in ("stuck", "raw_constant", "p_run", "significant", "run_len")])
    corroborated = pl.col("other_analyzer_score") > (np.inf if t_corr is None else t_corr)
    x = x.with_columns(pl.Series("stuck_confirmed", keep_stuck)).filter(pl.col("spike") | pl.col("stuck"))
    return x.with_columns(
        pl.when(~pl.col("spike")).then(None).when(corroborated).then(pl.lit("real event"))
        .otherwise(pl.lit("undetermined")).alias("spike_verdict"),
        pl.when(~pl.col("stuck")).then(None).when(~pl.col("stuck_confirmed")).then(pl.lit("false discovery"))
        .otherwise(pl.lit("measurement error")).alias("stuck_verdict"),
    ).with_columns(pl.concat_str(
        pl.when(pl.col("spike_verdict") == "real event").then(pl.lit("spike: corroborated by another analyzer"))
        .when(pl.col("spike")).then(pl.lit("spike: isolated (possible fault)")),
        pl.when(pl.col("stuck_verdict") == "false discovery").then(pl.lit("stuck: raw signal varies"))
        .when(pl.col("stuck")).then(pl.lit("stuck: frozen raw signal")),
        separator="; ", ignore_nulls=True).alias("reason"))


# ---------------------------------------------------------------- pipeline -----------------------------------------

def run() -> SimpleNamespace:
    """o5 pipeline: the problem (null data, base rate, winner's curse) → checks evaluated on injections → verdict of
    every real detection → verified catalogue."""
    days = load_station_days()
    x = days.select(FEATURES).to_numpy()
    k = int(pl.read_csv(TABLES / "o1_best_settings.csv").filter(pl.col("method") == "LOF")["param"][0])
    o2_best = pl.read_csv(TABLES / "o2_evaluation.csv").sort(pl.col("f1").round(6), "param",
                                                            descending=[True, False]).row(0, named=True)
    o3_best = {r["fault"]: r for r in pl.read_csv(TABLES / "o3_best_settings.csv").iter_rows(named=True)}
    t_spike = float(o3_best["spike"]["param"].split("= ")[1])
    min_len = int(o3_best["stuck sensor"]["param"].split()[2])

    # 2a. point and contextual anomalies
    point_ev = summarize(evaluate_days(lambda s: o1.inject_anomalies(x, s), lambda d, s: point_evidence(d, k, s)),
                         ["check"])
    cdays = o2.with_day_type(days)
    ctx_ev = summarize(evaluate_days(lambda s: o2.inject_contextual(cdays, s),
                                     lambda d, s: contextual_evidence(d, o2_best, s)), ["check"])
    # 2b. spikes, 2c. stuck sensors
    hourly = load_hourly_raw()
    spike_ev = summarize(evaluate_spikes(hourly, t_spike), ["check"])
    stuck_ev = summarize(evaluate_stuck(hourly, min_len), ["check"])
    chosen = {"point": choose(point_ev, "check"), "contextual": choose(ctx_ev, "check"),
              "spike": choose(spike_ev, "check"), "stuck sensor": choose(stuck_ev, "check")}
    evals = {"point": point_ev, "contextual": ctx_ev, "spike": spike_ev, "stuck sensor": stuck_ev}

    # 3. the real detections
    _, p_point, stab_point = point_evidence(x, k, O["seed"])
    pflags = days.select(*DAY, *FEATURES).join(scan("gold", "anomalies_point").select(*DAY, "point_anomaly").collect(),
                                               on=DAY, how="left", maintain_order="left")
    point = verify_days(pflags, p_point, stab_point, chosen["point"], "point")
    _, p_ctx, stab_ctx = contextual_evidence(cdays, o2_best, O["seed"])
    cflags = cdays.select(*DAY).join(scan("gold", "anomalies_contextual").collect(), on=DAY, how="left",
                                     maintain_order="left")
    context = verify_days(cflags, p_ctx, stab_ctx, chosen["contextual"], "contextual")
    corr_t = None if chosen["spike"].startswith("none") else float(chosen["spike"].split("≤ ")[1].rstrip(")"))
    stuck = stuck_evidence(hourly, min_len)
    alarms = verify_hourly(hourly, t_spike, corr_t, stuck, chosen["stuck sensor"])
    write(alarms.drop("value_raw"), "gold", "anomalies_temporal_verified")
    chance_regional = regional_chance(days, point.height)
    point, context = patterns(point, context)
    observed_regional = point.group_by("date").len("stations").filter(
        pl.col("stations") >= FD["regional_min_stations"]).height
    cat = catalogue(point, context, alarms)
    write(cat, "gold", "anomaly_catalogue_verified")

    # tables
    def fresh(name: str, check: str) -> dict:
        ev = evals[name]
        return ev.filter((pl.col("set") == "fresh") & (pl.col("check") == check)).row(0, named=True)

    before_after = pl.DataFrame([
        {"type": t, "check": chosen[t], **{f"{m}_before": fresh(t, "none (detector alone)")[m] for m in
                                         ("precision", "recall", "f1", "fbeta")},
         **{f"{m}_after": fresh(t, chosen[t])[m] for m in ("precision", "recall", "f1", "fbeta")}} for t in TYPES])
    selection_f1 = {"point": pl.read_csv(TABLES / "o1_best_settings.csv").filter(pl.col("method") == "LOF")["f1"][0],
                    "contextual": o2_best["f1"], "spike": o3_best["spike"]["f1"],
                    "stuck sensor": o3_best["stuck sensor"]["f1"]}
    optimism = pl.DataFrame([{"type": t, "f1_selection_seeds": selection_f1[t],
                              "f1_fresh_seeds": fresh(t, "none (detector alone)")["f1"]} for t in TYPES])
    optimism = optimism.with_columns((pl.col("f1_fresh_seeds") - pl.col("f1_selection_seeds")).alias("difference"))
    base = pl.DataFrame([{"type": t, "base_rate": pi,
                          "precision": precision_at_base_rate(fresh(t, "none (detector alone)")["recall"],
                                                              fresh(t, "none (detector alone)")["fpr"], pi)}
                         for t in ["point", "contextual", "spike"] for pi in FD["base_rates"]])
    detected = cat.select(pl.col(TYPES).sum()).unpivot(variable_name="type", value_name="detected")
    confirmed = cat.select(pl.col([f"{t} confirmed" for t in TYPES]).sum()).unpivot(variable_name="type",
                                                                                    value_name="confirmed")
    counts = detected.with_columns(confirmed["confirmed"]).with_columns(
        (pl.col("detected") - pl.col("confirmed")).alias("removed"),
        (100 * (1 - pl.col("confirmed") / pl.col("detected"))).alias("removed_pct"))
    by_type_verdict = pl.concat([
        point.group_by(pl.col("point_verdict").alias("verdict")).len("detections").with_columns(pl.lit("point").alias("type")),
        context.group_by(pl.col("contextual_verdict").alias("verdict")).len("detections")
        .with_columns(pl.lit("contextual").alias("type")),
        alarms.filter("spike").group_by(pl.col("spike_verdict").alias("verdict")).len("detections")
        .with_columns(pl.lit("spike (hours)").alias("type")),
        alarms.filter("stuck").group_by(pl.col("stuck_verdict").alias("verdict")).len("detections")
        .with_columns(pl.lit("stuck sensor (hours)").alias("type")),
    ]).pivot(on="verdict", index="type", values="detections").fill_null(0)
    by_type_verdict = by_type_verdict.select("type", *[v for v in VERDICTS if v in by_type_verdict.columns])
    removed_days = cat.filter("removed")
    return SimpleNamespace(
        n_days=days.height, n_hours=hourly.height, k=k, o2_best=o2_best, t_spike=t_spike, min_len=min_len,
        null=table(null_data(x, k), "o5_null_data"),
        skew=table(skewness(x), "o5_skewness"),
        lof_k=table(lof_k_fresh(x), "o5_lof_k_fresh"),
        optimism=table(optimism, "o5_optimism"),
        base=table(base, "o5_base_rate"),
        point_checks=table(point_ev, "o5_point_checks"),
        contextual_checks=table(ctx_ev, "o5_contextual_checks"),
        spike_checks=table(spike_ev, "o5_spike_checks"),
        stuck_checks=table(stuck_ev, "o5_stuck_checks"),
        chosen=chosen, before_after=table(before_after, "o5_before_after"),
        chance=table(chance_runs(stuck, min_len), "o5_stuck_chance_runs"),
        regional=table(chance_regional.with_columns(pl.lit(observed_regional).alias("observed_dates")),
                       "o5_regional_chance"),
        spike_loss=1 - fresh("spike", chosen["spike"])["recall"] / fresh("spike", "none (detector alone)")["recall"],
        point=point, context=context, alarms=alarms, catalogue=cat,
        p_calibration={a: float((p_point < a).mean()) for a in (0.01, 0.001)},
        verdicts=table(by_type_verdict, "o5_verdicts_by_type"),
        counts=table(counts, "o5_catalogue_before_after"),
        day_verdicts=table(cat.group_by("verdict").len("station_days").sort("station_days", descending=True),
                           "o5_station_days_by_verdict"),
        reasons=table(cat.filter(~pl.col("removed")).select(pl.col("reason").str.split("; ")).explode("reason")
                      .filter(pl.col("reason") != "").group_by("reason").len("station_days")
                      .sort("station_days", descending=True), "o5_reasons"),
        removed_examples=table(point.filter(pl.col("point_verdict") == "false discovery")
                               .sort("stability_point", "p_point", descending=[False, True]).head(10)
                               .select(*DAY, *FEATURES, "p_point", "stability_point"), "o5_point_false_discoveries"),
        n_detected=cat.height, n_removed=removed_days.height,
    )
