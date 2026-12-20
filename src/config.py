"""Shared constants: paths, seed, column names, and illustrative costs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "split_indices.json"
MODEL_PATH = ROOT / "models" / "pipeline.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42
MODEL_VERSION = "1.0"

# Illustrative assumptions, NOT measured factory costs.
COST_FN = 5000  # EUR per missed failure
COST_FP = 100  # EUR per unnecessary inspection

# Raw CSV name -> the name used everywhere in this project (including the API).
RENAME_COLUMNS = {
    "Type": "product_type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}
TARGET = "machine_failure"
CATEGORICAL_FEATURES = ["product_type"]
NUMERIC_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Never allowed as predictors: identifiers, and labels that reveal the target.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
LEAKAGE_COLUMNS = ["UDI", "Product ID"] + FAILURE_MODES + [TARGET]
