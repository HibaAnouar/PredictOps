"""Build one Pipeline: feature engineering -> encoding/scaling -> model."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.features import ENGINEERED_FEATURES, add_engineered_features


def build_pipeline(model, engineered=False, scale=False):
    """Return an unfitted Pipeline that accepts the six raw inputs.

    engineered: also compute the three engineered features.
    scale: standardize numeric columns (useful for logistic regression, not for trees).
    """
    numeric = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineered else [])
    preprocessor = ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(categories=[["L", "M", "H"]], sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("number", StandardScaler() if scale else "passthrough", numeric),
        ],
        remainder="drop",  # any column not listed above is ignored
        verbose_feature_names_out=False,
    )
    steps = [("preprocess", preprocessor), ("model", model)]
    if engineered:
        steps.insert(0, ("engineer", FunctionTransformer(add_engineered_features)))
    return Pipeline(steps)
