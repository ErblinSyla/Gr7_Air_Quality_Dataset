import numpy as np
import polars as pl
from scipy.stats import kurtosis

from steps.second_phase.eda import (
    NAMES,
    correlation_matrix,
    grouped_statistics,
    pairwise_correlations,
    seasonal_correlations,
    summary_statistics,
)


def _frame(values: list[float]) -> pl.DataFrame:
    n = len(values)
    data = {pollutant: values for pollutant in NAMES}
    data.update({
        "station_id": ["station-a"] * (n // 2) + ["station-b"] * (n - n // 2),
        "station_type": ["traffic"] * n,
        "season": ["winter"] * n,
        "heating_season": [True] * n,
    })
    return pl.DataFrame(data)


def test_summary_statistics_match_numpy_and_fisher_kurtosis():
    values = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    result = summary_statistics(_frame(values.tolist())).filter(pl.col("pollutant") == "SO2").row(0, named=True)
    mean, median, std = values.mean(), np.median(values), values.std(ddof=1)
    q1, q3 = np.quantile(values, [0.25, 0.75])

    assert result["count"] == values.size
    assert result["mean"] == mean
    assert result["median"] == median
    assert result["std"] == std
    assert result["variance"] == values.var(ddof=1)
    assert result["sk2"] == 3 * (mean - median) / std
    assert np.isclose(result["excess_kurtosis"], kurtosis(values, fisher=True, bias=False))
    assert result["iqr"] == q3 - q1
    assert result["cv_pct"] == 100 * std / mean


def test_grouped_statistics_cover_station_type_season_and_heating_groups():
    frame = _frame([1.0, 2.0, 4.0, 8.0])
    result = grouped_statistics(frame)

    assert {"station", "station_type", "season", "heating_season"} <= set(result["grouping"])
    station_a = result.filter((pl.col("grouping") == "station") & (pl.col("group") == "station-a")
                              & (pl.col("pollutant") == "SO2")).row(0, named=True)
    assert station_a["count"] == 2
    assert station_a["mean"] == 1.5
    assert result.filter((pl.col("grouping") == "season") & (pl.col("group") == "winter")
                         & (pl.col("pollutant") == "SO2"))["count"][0] == 4

def test_pearson_spearman_and_matrices_are_consistent():
    x = np.arange(1.0, 8.0)
    frame = pl.DataFrame({pollutant: x if index == 0 else x ** (index + 1)
                          for index, pollutant in enumerate(NAMES)})
    pairs = pairwise_correlations(frame)
    pearson = correlation_matrix(pairs, "pearson_r")
    spearman = correlation_matrix(pairs, "spearman_rho")
    p = pairs.filter((pl.col("pollutant_a") == NAMES[0]) & (pl.col("pollutant_b") == NAMES[1])).row(0, named=True)

    assert pairs.height == len(NAMES) * (len(NAMES) - 1) // 2
    assert p["spearman_rho"] == 1.0
    assert p["pearson_r"] < 1.0
    for matrix in (pearson, spearman):
        values = matrix.select(NAMES).to_numpy()
        assert np.allclose(values, values.T, equal_nan=True)
        assert np.allclose(np.diag(values), 1.0)


def test_seasonal_correlations_have_all_pairs_for_each_season():
    x = np.arange(1.0, 6.0)
    data = {pollutant: np.tile(x ** (index + 1), 4) for index, pollutant in enumerate(NAMES)}
    data["season"] = [season for season in ("winter", "spring", "summer", "autumn") for _ in x]
    result = seasonal_correlations(pl.DataFrame(data))

    assert result.height == 4 * len(NAMES) * (len(NAMES) - 1) // 2
    assert set(result["season"]) == {"winter", "spring", "summer", "autumn"}
    assert result["complete_pairs"].min() == 5
