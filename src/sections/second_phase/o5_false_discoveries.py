"""o5 report section: avoiding false discoveries – which detections of o1–o3 are not real anomalies, and their removal."""

from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from utils import CFG, md

O, FD = CFG["outliers"], CFG["false_discoveries"]
NONE = "none (detector alone)"


def fresh(ev: pl.DataFrame, check: str) -> dict:
    """Mean measures of one check on the fresh injections."""
    return ev.filter((pl.col("set") == "fresh") & (pl.col("check") == check)).row(0, named=True)


def fresh_table(ev: pl.DataFrame) -> pl.DataFrame:
    """The checks of one detector on the fresh injections, for the report."""
    return (ev.filter(pl.col("set") == "fresh")
            .select("check", "precision", "recall", "f1", pl.col("fbeta").alias("F0.5"),
                    pl.col("false_discoveries").round(1)))


def render(r: SimpleNamespace, figs: dict[str, str]) -> str:
    """Markdown text of the section; every number comes from the results of the step."""
    null = {row["rule"]: row for row in r.null.iter_rows(named=True)}
    rules = list(null)
    pct, z3, chi, bonf, bh = (null[x] for x in rules)
    lof_k = r.lof_k.sort("rank_fresh").row(0, named=True)
    chosen_k = r.lof_k.filter(pl.col("param") == r.k).row(0, named=True)
    opt = {row["type"]: row for row in r.optimism.iter_rows(named=True)}
    base = r.base.filter(pl.col("type") == "point")
    at = {row["base_rate"]: row["precision"] for row in base.iter_rows(named=True)}
    ba = {row["type"]: row for row in r.before_after.iter_rows(named=True)}
    counts = {row["type"]: row for row in r.counts.iter_rows(named=True)}
    verdicts = {row["type"]: row for row in r.verdicts.iter_rows(named=True)}
    chance = r.chance
    no2 = chance.filter(pl.col("pollutant") == "NO2").row(0, named=True)
    spike_none = fresh(r.spike_checks, NONE)
    t_low = min(FD["corroboration_t"])
    loss_t3 = 1 - fresh(r.spike_checks, "not corroborated (other analyzer ≤ 3)")["recall"] / spike_none["recall"]
    ctx_sig = fresh(r.contextual_checks, f"significant, Bonferroni α = {FD['alpha_main']:g}")
    ctx_none = fresh(r.contextual_checks, NONE)
    spike = verdicts["spike (hours)"]
    stuck = verdicts["stuck sensor (hours)"]
    regional = r.reasons.filter(pl.col("reason") == "point: regional episode")
    n_regional = int(regional["station_days"].sum()) if regional.height else 0
    repeated = r.reasons.filter(pl.col("reason") == "contextual: repeated in the month (suspected instrument problem)")
    n_repeated = int(repeated["station_days"].sum()) if repeated.height else 0
    episodes = (r.point.filter(pl.col("point_reason") == "point: regional episode")["date"].unique().sort()
                .cast(pl.String).to_list())
    rep_rows = (r.context.filter(pl.col("contextual_reason") == "contextual: repeated in the month (suspected instrument problem)")
                .group_by("station_id", "context_driver", pl.col("date").dt.strftime("%Y-%m").alias("month"))
                .agg(pl.len().alias("days"), (pl.col("value") < pl.col("usual_value")).all().alias("low"))
                .sort("days", "station_id", descending=[True, False]))
    rep_text = "" if rep_rows.is_empty() else (
        " The largest group: {days} days of {driver} at {station} in {month}, all {how} than usual.".format(
            days=rep_rows["days"][0], driver=rep_rows["context_driver"][0], station=rep_rows["station_id"][0],
            month=rep_rows["month"][0], how="lower" if rep_rows["low"][0] else "higher"))
    a = FD["alpha_main"]
    skew = r.skew.with_columns(pl.col("sk2_values", "sk2_log_values").round(2))
    o3_skew = skew.filter(pl.col("pollutant") == "O3").row(0, named=True)
    co = chance.filter(pl.col("pollutant") == "CO").row(0, named=True)
    reg = {row["rule"]: row for row in r.regional.iter_rows(named=True)}
    reg_date, reg_window = list(reg.values())
    lost_regional = r.point.filter((pl.col("point_reason") == "point: regional episode")
                                   & (pl.col("stability_point") < 0.9)).height
    removed_examples = r.removed_examples.with_columns(pl.col("PM10", "PM2_5", "NO2", "O3", "SO2", "CO").round(1))
    return f"""
## 5. Avoiding false discoveries

Sections 1–4 *detect* anomalies; this section removes the detections that are **not real anomalies**. Seen as a
statistical test, every detection is a decision about one object – a station-day, an hour, a run of hours – with the
null hypothesis H0: *the object is normal*. A **false discovery** is a type I error: a normal object that is flagged.
A missed anomaly is a type II error. Among the flagged objects the share of false discoveries is the **false discovery
rate**, FDR = FP / (TP + FP) = 1 − precision.

The lecture names three causes of an anomaly (week VI): a measurement error, a different mechanism (a real event) and
natural variation ("values in the tails of a Gaussian distribution"). A detection caused by natural variation is a
false discovery, and so is a detection whose claimed cause turns out to be wrong (a "frozen sensor" whose raw signal was
moving). The lecture's rule is that anomalies caused by errors are corrected or removed, while anomalies from a
different mechanism are of the greatest interest. This section therefore gives every detection one of four verdicts:
**false discovery** (removed from the catalogue), **measurement error** (only where the raw data prove it),
**real event** or **undetermined** (a real anomaly whose cause cannot be decided from the data, with the evidence in
the column `reason`).

The section is built from the methods of the lectures: the statistical approach of week VII (z-score threshold,
Mahalanobis distance as the test statistic, Grubbs' test, which divides α by 2N because N values are tested – the same
idea as the Bonferroni correction used here), the skewness coefficient and the log transform of week X, simple random
sampling without replacement (weeks III and V) for the stability of a detection, and precision, recall and F1 of the
exercises. Two additions come from basic statistics: Bayes' theorem (base-rate fallacy) and, only as a comparison, the
Benjamini–Hochberg correction.

### 5.1 Why the detections contain false discoveries
**Multiple testing.** o1 and o2 test {r.n_days:,} station-days, o3 about {r.n_hours / 1e6:.1f} million hours. If a test
has a false positive rate α, then on N normal objects it makes about α·N false discoveries, even when there is
no anomaly at all. To show this, the rules were applied to **{FD["null_replicates"]} simulated data sets without any
anomaly** (null data): a multivariate Gaussian with the robust covariance of the standardized log values of the real
station-days, of the same size. On this data every flagged day is false by construction:
{md(r.null.select("rule", pl.col("null_false_discoveries").alias("false discoveries on null data (mean)"),
                  pl.col("null_pct").alias("% of days"), pl.col("real_discoveries").alias("discoveries on real data"),
                  pl.col("real_pct").alias("% of real days")))}
{figs["null"]}
- The **percentile rule of o1–o2** always flags {pct["null_pct"]:.0f}% of the days, so on data without anomalies it
  makes {pct["null_false_discoveries"]:.0f} false discoveries. It ranks the days well (sections 1–2), but it does not
  test whether the top 1% are really different.
- The static threshold **|z| > 3** of the lecture is tested for 6 pollutants per day. It makes
  {z3["null_false_discoveries"]:.0f} false discoveries on null data, more than the 0.27% of a single test,
  because six chances per day add up.
- The **χ² test without a correction** keeps its promise on null data (≈ 1% at α = 0.01), but that still means
  {chi["null_false_discoveries"]:.0f} false days.
- **Bonferroni** (every day must have p < α/N, the same idea as α/(2N) in Grubbs' test) makes
  {bonf["null_false_discoveries"]:.1f} false discoveries: practically none. The probability of even one false
  discovery among all N days stays below α. For comparison, the **Benjamini–Hochberg** correction, which allows a share
  q of false discoveries among the discoveries, also makes {bh["null_false_discoveries"]:.1f}. On the real data it is
  less strict than Bonferroni ({bh["real_discoveries"]:,} vs {bonf["real_discoveries"]:,} days).

**Skewness (week X).** The χ² test assumes a Gaussian. The pollutants are right-skewed, so a high but normal day would
look extreme. Pearson's coefficient SK2 = 3·(mean − median)/sd of the station-day means, before and after log(1 + x):
{md(skew)}
The log brings SK2 close to 0 for the right-skewed pollutants. O3 is already almost symmetric
(SK2 = {o3_skew["sk2_values"]:.2f}), and the log makes it left-skewed ({o3_skew["sk2_log_values"]:.2f}). The test is
therefore done on the log values, but it remains an approximation: on the real data the χ² test flags
{100 * r.p_calibration[0.01]:.1f}% of the days at α = 0.01 and {100 * r.p_calibration[0.001]:.1f}% at α = 0.001, many
times the expected share. The tails are heavier than Gaussian, so the p-values are too small for many normal days. This
is why the χ² test is not used alone. It is one piece of evidence together with stability (5.2).

**Base-rate fallacy.** Real anomalies are rare. By Bayes' theorem, the probability that an alarm is real is
P(anomaly | alarm) = TPR·π / (TPR·π + FPR·(1 − π)), where π is the share of real anomalies. With the recall (TPR) and
the false positive rate of the point detector measured on fresh injections, P(anomaly | alarm) is {at[0.01]:.2f} when
1% of the days are anomalous, {at[0.001]:.2f} at 0.1% and {at[0.1]:.2f} at 10%:
{figs["base"]}
(For the spikes the curve passes the injected share of {100 * O["spike_share"]:g}% at the precision of section 3.)
The share of real anomalies in the real data is not known. If it is lower than the injected 1%, most alarms of the
detectors are false, even with an F1 that looks good on the injected data.

**Winner's curse.** o1–o3 chose every parameter as the best of many settings, and reported the F1 on the *same*
injections. The best of many noisy estimates is usually too high. Every chosen setting was therefore evaluated again on
**fresh injections** (seeds {", ".join(map(str, FD["fresh_seeds"]))}), which were never used for a choice:
{md(r.optimism)}
The point detector loses {-opt["point"]["difference"]:.3f} F1 on fresh injections. It had the largest grid of settings,
so it is also the most optimistic one. The other detectors lose almost nothing. The same check for every n_neighbors of
LOF:
{md(r.lof_k.select("param", "f1_selection", "f1_fresh", "rank_selection", "rank_fresh"))}
On fresh injections n_neighbors = {lof_k["param"]:.0f} is first ({lof_k["f1_fresh"]:.3f}) and the chosen
n_neighbors = {r.k} is rank {chosen_k["rank_fresh"]} ({chosen_k["f1_fresh"]:.3f}). The difference between the best
values (about 0.01) is smaller than the spread between seeds. The *ranking* is stable (small and medium neighbourhoods
are best, 50–100 are clearly worse), but the exact optimum is not a real finding. All numbers below are therefore
reported on the fresh injections. The checks are chosen on the selection seeds and evaluated on the fresh ones.

### 5.2 Checks of the detections
Every detection is checked with evidence that the detector itself did not use. Every check is evaluated like the
detectors, with injected anomalies whose labels are known. The check is chosen on the selection seeds and reported on
the fresh seeds, with **F0.5** = (1 + β²)·P·R / (β²·P + R), β = 0.5. This is the F1 of the exercises (β = 1) with a
weight: precision counts more than recall, because the goal of this step is to remove false discoveries. F1 is not
suitable here: every check also removes a few true anomalies, and F1 weighs a lost true anomaly as much as a removed
false one. With F1 no check of the point anomalies would be chosen, even one that removes two to three false alarms for
every true one (see the tables; F1 is shown next to F0.5). Recall still counts, so a check that removes everything is not
chosen.

| Detection | Check | Idea |
|---|---|---|
| point (station-day) | significance + stability | the day is significantly far from the normal profile (robust Mahalanobis on the log values, χ² p-value, Bonferroni over all days) and it is flagged again in repeated random samples of the data |
| contextual (station-day) | significance + stability | the same on the context residuals of section 2 |
| isolated spike (hour) | corroboration | a plume or a fire raises pollutants that are measured by *different* analyzers of the station in the same hour; a fault of one analyzer does not. NO/NO2/NOx (one analyzer) and PM10/PM2.5 (one monitor) cannot confirm each other |
| stuck sensor (run of hours) | provenance | the flat line must exist in the *raw* signal; a flat line that appears only after the cleaning of phase I is not a frozen analyzer (a chance test of the run length is shown as an explanation) |

**Stability** uses sampling from the lectures: {FD["subsamples"]} simple random samples without replacement (SRSWOR),
each with {100 * FD["subsample_frac"]:.0f}% of the days, are drawn; the detector runs on every sample alone. Stability
is the share of the samples in which the day is flagged again by the same detector and threshold. A day that is only just above the threshold, or
whose low density depends on a few neighbours, appears and disappears. It is fragile, and therefore a likely false
discovery.

**Point anomalies** (LOF, n_neighbors = {r.k}; fresh injections):
{md(fresh_table(r.point_checks))}
Both kinds of evidence remove more false than true detections: significance removes the days that are locally sparse
for LOF but not unusual for the multivariate model, and stability removes the borderline days. The stricter the check,
the higher the precision and the lower the recall. (A further rule, PM2.5 above PM10 beyond the tolerance of phase
I = physically impossible = measurement error, never fires: phase I already removed these hours.)
**Choice (highest F0.5): {r.chosen["point"]}**. Precision rises from {ba["point"]["precision_before"]:.2f} to
{ba["point"]["precision_after"]:.2f} (FDR from {1 - ba["point"]["precision_before"]:.2f} to
{1 - ba["point"]["precision_after"]:.2f}), and recall falls from {ba["point"]["recall_before"]:.2f} to
{ba["point"]["recall_after"]:.2f}.

**Contextual anomalies** (LOF on the residuals of section 2; fresh injections):
{md(fresh_table(r.contextual_checks))}
Here significance separates little: at α = {a:g} it keeps {ctx_sig["flagged"]:.0f} of {ctx_none["flagged"]:.0f}
flagged days. The residuals are robust z-scores with heavy tails, so most days in the top 1% have a tiny p-value.
Stability separates much better: a wrong-season or wrong-station day stays unusual in every sample, while a normal day
at the edge of its context group does not. **Choice (highest F0.5): {r.chosen["contextual"]}**. Precision rises from
{ba["contextual"]["precision_before"]:.2f} to {ba["contextual"]["precision_after"]:.2f}, at the cost of recall
({ba["contextual"]["recall_before"]:.2f} → {ba["contextual"]["recall_after"]:.2f}); F1 falls from
{ba["contextual"]["f1_before"]:.2f} to {ba["contextual"]["f1_after"]:.2f}. The contextual detector was the least
precise detector ({1 - ctx_none["precision"]:.0%} of its alarms false), so the check removes most of its alarms: the
remaining ones are much more reliable, but {1 - ba["contextual"]["recall_after"] / ba["contextual"]["recall_before"]:.0%}
of the real contextual anomalies that the detector found are removed as well. This is the price of the strict check, and the reason why the removed days stay in the catalogue
with their reason.

**Spikes** (t = {r.t_spike:g}; fresh injections; precision on hours, recall on spikes):
{md(fresh_table(r.spike_checks))}
On the injected data, {spike_none["false_discoveries"]:,.0f} of {spike_none["flagged"]:,.0f} alarms are natural peaks.
These are much more often corroborated by another analyzer than the injected faults are. But the check also has a
cost: {100 * r.spike_loss:.0f}% of the injected faults that the detector found are corroborated *by chance* (another
analyzer happens to change strongly in the same hour) and are lost. The lower the limit t of the other analyzer, the
more false alarms are removed, but also the more real faults ({100 * loss_t3:.0f}% at t = 3, {100 * r.spike_loss:.0f}%
at t = {t_low:g}). The grid stops at t = {t_low:g} on purpose: below about two robust standard deviations a change of
another analyzer is ordinary hour-to-hour noise, and "corroborated" would only mean that another pollutant changed at
all. **Choice:
{r.chosen["spike"]}**. Precision rises from {ba["spike"]["precision_before"]:.2f} to {ba["spike"]["precision_after"]:.2f}.
A corroborated spike is not deleted as an anomaly. It is a **real short event** (e.g. traffic or a plume that raises NO
and CO together), so it is a false discovery *of a sensor fault*. An uncorroborated spike is **undetermined**, a
possible fault: a real plume can also reach only one analyzer, e.g. SO2 from a chimney near the station, and the data
cannot tell the two apart.

**Stuck sensors** (L = {r.min_len} h; fresh injections; precision on hours, recall on runs):
{md(fresh_table(r.stuck_checks))}
Expected number of runs ≥ {r.min_len} equal values by chance (geometric null) and the flagged runs in the real data:
{md(chance)}
The provenance check removes almost all false discoveries of the stuck detector: precision rises from
{ba["stuck sensor"]["precision_before"]:.2f} to {ba["stuck sensor"]["precision_after"]:.2f}, with practically the same
recall. In the real data, {no2["raw_varies"]} of the {no2["flagged_runs"]} flagged NO2 runs are runs of 0 whose
**raw values varied**. Phase I set the small negative readings of a clean station to 0, which made the line flat after
the cleaning. The analyzer was measuring noise around zero, not frozen (section 3.3 already pointed at this).
**Choice: {r.chosen["stuck sensor"]}**.

The chance test (column `significant`: p = q^(L−1) < α/m with Bonferroni over all m runs) is shown, but it is **not used
as a check**. Over millions of runs Bonferroni is so strict that a single 4-hour run in a series with coarse values can
never be significant, although such runs occur many times more often than chance allows (e.g. CO:
{co["flagged_runs"]} flagged runs where {co["expected_by_chance"]:.1f} are expected). As a check, it would remove real
frozen runs.

{figs["checks"]}
Summary of the chosen checks (fresh injections):
{md(r.before_after)}

### 5.3 False discoveries removed from the real catalogue
The chosen checks were applied to the real detections of sections 1–3:
{md(r.verdicts)}
{figs["verdicts"]}
- **Point:** {verdicts["point"]["false discovery"]} of {counts["point"]["detected"]} days are not confirmed and
  removed. {n_regional} days belong to a **regional episode**: ≥ {FD["regional_min_stations"]} stations flagged on the
  same date ({", ".join(episodes) or "none"}). They are kept as real events, also the {lost_regional} of them that
  are not stable on their own: the stations are counted *before* any day is removed, because the agreement of several
  independent stations is evidence of its own (like the second analyzer for a spike). It is strong evidence: if the
  detector flagged days at random, a date with ≥ {FD["regional_min_stations"]} flagged stations would be expected
  {reg_date["expected_dates_by_chance"]:.1f} times in the whole period; there are {reg_date["observed_dates"]}. The
  dust episode of March 2020 (section 1.12) is therefore kept completely. A window of ±1 day is not used: by chance it
  would already give {reg_window["expected_dates_by_chance"]:.0f} "regional" dates.
- **Contextual:** {verdicts["contextual"]["false discovery"]} of {counts["contextual"]["detected"]} days are removed.
  {n_repeated} confirmed days repeat at the same station, pollutant and month in the same direction. This points to
  an instrument problem, but without the log of the instrument it is not proven, so they stay undetermined with this
  reason.{rep_text}
- **Spikes:** {spike["real event"]:,} of {spike["real event"] + spike["undetermined"]:,} spike hours are
  corroborated by another analyzer (real short events), and {spike["undetermined"]:,} are isolated (possible faults,
  undetermined).
- **Stuck sensors:** {stuck["false discovery"]:,} of {stuck["false discovery"] + stuck["measurement error"]:,} stuck hours
  are false discoveries (the raw signal varied), and {stuck["measurement error"]:,} hours are frozen in the raw signal
  too.

Station-days of the catalogue of section 4 by type, before and after removing the false discoveries (a spike day stays
in the catalogue as a real event or an error):
{md(r.counts)}
Verdict of the station-days (the most serious verdict of the detections of the day):
{md(r.day_verdicts)}
Of the {r.n_detected:,} station-days of the catalogue, **{r.n_removed:,} are removed**, because every detection of the
day is a false discovery. They remain in `data/gold/anomaly_catalogue_verified.parquet` with `removed = true` and the
reason, so the decision can be traced and reversed. Evidence on the kept days (a kept day can also carry a removed
detection, e.g. a confirmed spike and an unconfirmed point anomaly):
{md(r.reasons)}
The removed point anomalies with the lowest stability (least reproducible), for example:
{md(removed_examples)}
These days are flagged only for some samples of the data: whether they are in the top 1% depends on which other days
are present, not on the day itself. This is natural variation: the cause that the lecture does not count as a real
anomaly.

### 5.4 Decisions on false discoveries
| Decision | Reason |
|---|---|
| Every detection is treated as a test of H0 "normal"; the false discoveries are the type I errors | there is no label; the error rate has to be controlled, not only the ranking |
| Bonferroni correction (α/N) instead of a fixed α per object | on null data a fixed α or the percentile rule makes about α·N false discoveries, Bonferroni practically none; it is the idea of Grubbs' test of the lecture (α/2N) |
| Benjamini–Hochberg only as a comparison | it is not part of the lectures; on null data it gives the same result as Bonferroni |
| The test on log values | the pollutants are right-skewed (SK2 > 0, week X); the log brings SK2 close to 0 |
| Every check evaluated with injected anomalies, chosen on the selection seeds and reported on fresh seeds | avoids the winner's curse of choosing and reporting on the same data |
| F0.5 (the F1 of the exercises with more weight on precision) for the choice | the goal is to remove false discoveries; with F1 no check of the point anomalies would be chosen, while recall still prevents removing too much |
| The chance test of stuck runs is shown, not used | Bonferroni over millions of runs would remove real frozen runs that are far more frequent than chance |
| Stability with repeated SRSWOR samples | a real anomaly does not depend on which other days are in the data |
| The χ² p-value is never used alone | the real data has heavier tails than a Gaussian ({100 * r.p_calibration[0.01]:.1f}% of the days below α = 0.01) |
| A corroborated spike is a real event, not a fault | a fault of one analyzer cannot appear in an independent instrument at the same hour |
| An isolated spike is undetermined, not a measurement error | a real plume can reach a single analyzer; "measurement error" only where the raw data prove it |
| Regional episodes counted before the removal, on the same date | the agreement of ≥ 3 stations is independent evidence ({reg_date["expected_dates_by_chance"]:.1f} such dates expected by chance); a ±1 day window would be too loose |
| A flat line that exists only after cleaning is a false discovery | the raw signal shows that the analyzer was not frozen |
| False discoveries are removed from the catalogue, the measurements are not changed | removing a detection is a decision about the alarm, not about the value; measurement errors are marked (`verdict`) so that the next analysis can exclude them |
"""
