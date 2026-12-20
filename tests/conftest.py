"""Shared fixtures. Tests use small invented data: no download, no lengthy training."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import FAILURE_MODES, RENAME_COLUMNS
from src.data_loader import get_features_target
from src.preprocessing import build_pipeline


@pytest.fixture
def raw_data():
    """300 fake rows with the same columns as the UCI file."""
    rng = np.random.default_rng(0)
    n = 300
    data = pd.DataFrame(
        {
            "UDI": range(1, n + 1),
            "Product ID": [f"M{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1.5, n),
            "Rotational speed [rpm]": rng.integers(1200, 2800, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
        }
    )
    data["Machine failure"] = (data["Torque [Nm]"] > 50).astype(int)
    for mode in FAILURE_MODES:
        data[mode] = 0
    data["OSF"] = data["Machine failure"]
    return data


@pytest.fixture
def data(raw_data):
    """The same rows with the project's short column names."""
    return raw_data.rename(columns=RENAME_COLUMNS)


@pytest.fixture
def fitted_pipeline(data):
    X, y = get_features_target(data)
    return build_pipeline(LogisticRegression(max_iter=1000), engineered=True, scale=True).fit(X, y)


@pytest.fixture
def model_files(fitted_pipeline, tmp_path):
    """Save a tiny model and its metadata in a temporary folder."""
    model_path, metadata_path = tmp_path / "pipeline.joblib", tmp_path / "metadata.json"
    joblib.dump(fitted_pipeline, model_path)
    metadata = {"model_version": "test", "model_type": "Logistic", "decision_threshold": 0.3}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, metadata_path
