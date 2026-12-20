import numpy as np

from monitoring.drift_report import count_bad_rows, input_drift, population_stability_index
from src.config import FEATURE_COLUMNS


def test_psi_is_zero_for_identical_data_and_grows_with_the_shift():
    reference = np.random.default_rng(0).normal(0, 1, 5000)
    assert population_stability_index(reference, reference) == 0
    small = population_stability_index(reference, reference + 0.2)
    large = population_stability_index(reference, reference + 1)
    assert 0 < small < large


def test_only_the_shifted_input_is_flagged(data):
    reference = data[FEATURE_COLUMNS]
    shifted = reference.assign(torque=reference["torque"] + 20)
    flagged = [row["feature"] for row in input_drift(reference, shifted) if row["drift"]]
    assert flagged == ["torque"]


def test_bad_rows_are_counted(data):
    X = data[FEATURE_COLUMNS].copy()
    X.loc[0, "torque"] = np.nan
    X.loc[1, "air_temperature"] = 27.0
    X.loc[2, "product_type"] = "X"
    missing, invalid = count_bad_rows(X)
    assert (missing.sum(), invalid.sum()) == (1, 2)
