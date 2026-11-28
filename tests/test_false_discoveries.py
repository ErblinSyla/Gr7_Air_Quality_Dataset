"""Checks of the statistics of o5 (avoiding false discoveries) on known examples."""

import numpy as np
import polars as pl
import pytest

from steps.second_phase.o5_false_discoveries import (
    benjamini_hochberg,
    bonferroni,
    fbeta,
    mahalanobis_p,
    pearson_sk2,
    precision_at_base_rate,
    stability,
)
from utils import CFG, DATA, TABLES, scan

# The 15 p-values of the example in Benjamini & Hochberg (1995): BH at q = 0.05 rejects 4, Bonferroni 3.
BH_1995 = np.array([0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262,
                    0.5719, 0.6528, 0.7590, 1.0000])


def test_benjamini_hochberg_paper_example():
    rejected = benjamini_hochberg(BH_1995, 0.05)
    assert rejected.sum() == 4 and rejected[:4].all()
    assert bonferroni(BH_1995, 0.05).sum() == 3


def test_benjamini_hochberg_does_not_depend_on_order():
    rng = np.random.default_rng(0)
    order = rng.permutation(len(BH_1995))
    assert (benjamini_hochberg(BH_1995[order], 0.05) == benjamini_hochberg(BH_1995, 0.05)[order]).all()
    assert not benjamini_hochberg(np.array([0.5, 0.9]), 0.05).any()


def test_benjamini_hochberg_controls_false_discoveries_on_null_p_values():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=100_000)  # every hypothesis is true: any discovery is false
    assert (p < 0.05).sum() > 4000  # without a correction about 5% are "discoveries"
    assert benjamini_hochberg(p, 0.05).sum() <= 5


def test_base_rate_fallacy():
    # 99% sensitivity, 1% false positive rate and 1% real anomalies: only half of the alarms are real
    assert precision_at_base_rate(0.99, 0.01, 0.01) == pytest.approx(0.5)
    assert precision_at_base_rate(0.99, 0.01, 0.001) < 0.1


def test_fbeta():
    assert fbeta(0.6, 0.6) == pytest.approx(0.6)
    assert fbeta(0.8, 0.4, beta=1) == pytest.approx(2 * 0.8 * 0.4 / 1.2)  # beta = 1 is F1
    assert fbeta(0.8, 0.4) > fbeta(0.4, 0.8)  # beta = 0.5 favours precision
    assert fbeta(0.0, 0.0) == 0.0


def test_pearson_skewness_coefficient():
    rng = np.random.default_rng(4)
    assert pearson_sk2(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))[0] == pytest.approx(0.0)
    right = rng.lognormal(0, 1, (50_000, 1))
    assert pearson_sk2(right)[0] > 0.5  # long right tail: mean > median
    assert abs(pearson_sk2(np.log(right))[0]) < 0.05  # the log makes it symmetric


def test_mahalanobis_p_values_are_uniform_for_gaussian_data():
    rng = np.random.default_rng(2)
    v = rng.multivariate_normal(np.zeros(3), [[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]], 20_000)
    p = mahalanobis_p(v)
    assert np.mean(p < 0.01) == pytest.approx(0.01, abs=0.005)
    v[0] = [3, -3, 0]  # against the correlation
    assert mahalanobis_p(v)[0] < 1e-6


def test_stability_of_a_clear_and_a_random_detection():
    rng = np.random.default_rng(3)
    n = 1000
    clear = stability(lambda idx: idx == 0, n, 0)  # object 0 is always flagged
    coin = stability(lambda idx: rng.uniform(size=len(idx)) < 0.5, n, 0)
    assert clear[0] == 1 and clear[1:].max() == 0
    assert 0.2 < np.median(coin) < 0.8


# ---------------------------------------------------------------- outputs of o5 (run `python run_all.py phase2` first)


needs_outputs = pytest.mark.skipif(not (DATA / "gold" / "anomaly_catalogue_verified.parquet").exists(),
                                   reason="o5 outputs not found: run `python run_all.py phase2` first")
TYPES = ["point", "contextual", "spike", "stuck sensor"]


def test_fresh_seeds_are_never_used_for_a_choice():
    assert not set(CFG["false_discoveries"]["fresh_seeds"]) & set(CFG["outliers"]["eval_seeds"])


@needs_outputs
def test_verified_catalogue_keeps_every_detection_of_o4():
    old = scan("gold", "anomaly_catalogue").collect()
    new = scan("gold", "anomaly_catalogue_verified").collect()
    assert new.height == old.height and new.select("station_id", "date").is_unique().all()
    for t in TYPES:
        assert new[t].sum() == old[t].sum()
        assert (new[f"{t} confirmed"] <= new[t]).all()


@needs_outputs
def test_a_day_is_removed_only_if_every_detection_is_false():
    cat = scan("gold", "anomaly_catalogue_verified").collect()
    removed = cat.filter("removed")
    assert (removed["verdict"] == "false discovery").all()
    assert not removed.select(pl.any_horizontal(f"{t} confirmed" for t in TYPES)).to_series().any()
    kept = cat.filter(~pl.col("removed"))
    assert kept.select(pl.any_horizontal(f"{t} confirmed" for t in TYPES)).to_series().all()


@needs_outputs
def test_checks_raise_precision_on_fresh_injections():
    ba = pl.read_csv(TABLES / "o5_before_after.csv")
    assert ba.height == 4
    assert (ba["precision_after"] >= ba["precision_before"]).all()


@needs_outputs
def test_null_data_corrections_control_false_discoveries():
    null = pl.read_csv(TABLES / "o5_null_data.csv")
    assert null["null_pct"][0] == pytest.approx(100 - CFG["outliers"]["threshold_percentile"], abs=0.01)
    corrected = null.filter(pl.col("rule").str.contains("Bonferroni|Benjamini"))
    assert corrected.height == 2 and (corrected["null_false_discoveries"] <= 2).all()


@needs_outputs
def test_stuck_false_discoveries_have_a_varying_raw_signal():
    alarms = scan("gold", "anomalies_temporal_verified").collect()
    false = alarms.filter(pl.col("stuck_verdict") == "false discovery")
    assert false.height > 0 and (~false["raw_constant"]).all()
    assert (alarms.filter(pl.col("spike_verdict") == "real event")["other_analyzer_score"] > 0).all()


@needs_outputs
def test_regional_episodes_are_never_removed():
    cat = scan("gold", "anomaly_catalogue_verified").collect().filter("point")
    dates = cat.group_by("date").len().filter(pl.col("len") >= CFG["false_discoveries"]["regional_min_stations"])
    regional = cat.filter(pl.col("date").is_in(dates["date"].to_list()))
    assert regional.height > 0
    assert (regional["point_verdict"] == "real event").all() and regional["point confirmed"].all()
    assert not regional["removed"].any()


@needs_outputs
def test_measurement_error_only_where_the_raw_data_prove_it():
    alarms = scan("gold", "anomalies_temporal_verified").collect()
    assert "measurement error" not in alarms["spike_verdict"].drop_nulls().to_list()
    errors = alarms.filter(pl.col("stuck_verdict") == "measurement error")
    assert errors["raw_constant"].all()
