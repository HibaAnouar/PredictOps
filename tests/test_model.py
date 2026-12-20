import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import NUMERIC_FEATURES
from src.data_loader import get_features_target
from src.evaluate import compute_metrics
from src.preprocessing import build_pipeline
from src.threshold import cost_table, error_cost, select_threshold


def test_preprocessor_output_columns(data):
    X, y = get_features_target(data)
    pipeline = build_pipeline(LogisticRegression(), scale=True).fit(X, y)
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert names == ["product_type_L", "product_type_M", "product_type_H", *NUMERIC_FEATURES]


def test_scaler_learns_from_training_rows_only(data):
    X, y = get_features_target(data)
    pipeline = build_pipeline(LogisticRegression(), scale=True).fit(X[:200], y[:200])
    scaler = pipeline.named_steps["preprocess"].named_transformers_["number"]
    learned = scaler.mean_.copy()
    assert learned == pytest.approx(X[:200][NUMERIC_FEATURES].mean().to_numpy())
    pipeline.predict_proba(X[200:].assign(torque=999.0))
    assert np.array_equal(scaler.mean_, learned)  # predicting never re-fits


def test_one_row_scores_the_same_alone_or_in_a_batch(data, fitted_pipeline):
    X, _ = get_features_target(data)
    batch = fitted_pipeline.predict_proba(X)[:, 1]
    alone = fitted_pipeline.predict_proba(X.iloc[[7]])[0, 1]
    assert alone == pytest.approx(batch[7])


def test_unknown_product_type_is_rejected(data, fitted_pipeline):
    X, _ = get_features_target(data)
    with pytest.raises(ValueError):
        fitted_pipeline.predict_proba(X.assign(product_type="X"))


def test_save_and_reload_gives_identical_predictions(data, fitted_pipeline, model_files):
    X, _ = get_features_target(data)
    reloaded = joblib.load(model_files[0])
    assert np.array_equal(reloaded.predict_proba(X), fitted_pipeline.predict_proba(X))


@pytest.mark.parametrize("fp, fn, cost", [(90, 1, 14_000), (20, 3, 17_000), (3, 6, 30_300)])
def test_error_cost_matches_the_specification_table(fp, fn, cost):
    assert error_cost(fn, fp) == cost


def test_threshold_minimises_cost():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    table = cost_table(y, scores)
    threshold = select_threshold(table)
    # Catching the failure scored 0.4 is worth the one false alarm at 0.6.
    assert 0.2 < threshold <= 0.4
    assert table["cost"].min() == 100


def test_metrics_on_a_toy_example():
    y = np.array([0, 0, 0, 1, 1])
    metrics = compute_metrics(y, np.array([0.1, 0.2, 0.6, 0.4, 0.9]), threshold=0.5)
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 1, 1, 2)
    assert metrics["precision"] == metrics["recall"] == 0.5
    assert metrics["average_precision"] == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
