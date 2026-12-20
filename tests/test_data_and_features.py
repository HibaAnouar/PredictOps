import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS
from src.data_loader import check_no_leakage, get_features_target, split_data, validate_schema
from src.features import add_engineered_features


def test_engineered_features_match_hand_calculation():
    row = pd.DataFrame(
        {
            "air_temperature": [300.0],
            "process_temperature": [310.0],
            "rotational_speed": [1500],
            "torque": [40.0],
            "tool_wear": [100],
        }
    )
    result = add_engineered_features(row).iloc[0]
    assert result["temperature_difference"] == pytest.approx(10)
    assert result["rotational_power"] == pytest.approx(2000 * np.pi)  # 40 * 1500 * 2pi / 60
    assert result["strain_proxy"] == pytest.approx(4000)
    assert "strain_proxy" not in row.columns  # the input is not modified


def test_valid_schema_is_accepted(raw_data):
    validate_schema(raw_data)


def break_missing_column(df):
    return df.drop(columns="Torque [Nm]")


def break_extra_column(df):
    return df.assign(future_failure=0)


def break_missing_value(df):
    df.loc[0, "Torque [Nm]"] = np.nan
    return df


def break_type(df):
    df.loc[0, "Type"] = "X"
    return df


def break_target(df):
    df.loc[0, "Machine failure"] = 2
    return df


def break_numeric(df):
    return df.astype({"Torque [Nm]": str})


@pytest.mark.parametrize(
    "break_data",
    [
        break_missing_column,
        break_extra_column,
        break_missing_value,
        break_type,
        break_target,
        break_numeric,
    ],
)
def test_invalid_schema_is_rejected(raw_data, break_data):
    with pytest.raises(ValueError):
        validate_schema(break_data(raw_data))


def test_predictors_exclude_every_leakage_column(data):
    X, _ = get_features_target(data)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not set(X.columns) & set(LEAKAGE_COLUMNS)


@pytest.mark.parametrize("column", LEAKAGE_COLUMNS)
def test_leakage_column_raises(data, column):
    X, _ = get_features_target(data)
    with pytest.raises(ValueError, match="Leakage"):
        check_no_leakage(X.assign(**{column: 0}))


def test_split_is_stratified_disjoint_and_reproducible(data):
    train, validation, test = split_data(data)
    assert [len(train), len(validation), len(test)] == [210, 45, 45]
    all_rows = [*train.index, *validation.index, *test.index]
    assert sorted(all_rows) == list(data.index)  # each row appears exactly once
    rates = [part["machine_failure"].mean() for part in (train, validation, test)]
    assert max(rates) - min(rates) < 0.03
    assert split_data(data)[2].index.equals(test.index)
