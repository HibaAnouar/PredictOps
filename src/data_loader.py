"""Download, validate and split the AI4I 2020 dataset.

Run:  python -m src.data_loader
"""

import hashlib
import io
import json
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FAILURE_MODES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    RENAME_COLUMNS,
    SEED,
    SPLIT_PATH,
    TARGET,
)

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
# SHA-256 of the CSV used for the reported results. A mismatch means the data changed.
EXPECTED_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
EXPECTED_ROWS = 10_000
EXPECTED_FAILURES = 339


def file_sha256(path=RAW_DATA_PATH):
    """Return the fingerprint of a file; it changes if even one byte changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_data(path=RAW_DATA_PATH):
    """Download the official UCI zip and extract its CSV, unless already present."""
    if not path.exists():
        print(f"Downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read("ai4i2020.csv"))
    if file_sha256(path) != EXPECTED_SHA256:
        raise ValueError(f"{path} does not match the expected dataset (SHA-256 differs).")
    return path


def validate_schema(df):
    """Raise ValueError if the raw data does not look as documented."""
    expected = {"UDI", "Product ID", *RENAME_COLUMNS, *FAILURE_MODES}
    missing = expected - set(df.columns)
    unexpected = set(df.columns) - expected
    if missing or unexpected:
        raise ValueError(
            f"Schema mismatch. Missing: {sorted(missing)}. Unexpected: {sorted(unexpected)}."
        )
    if df.isna().any().any():
        raise ValueError("The dataset contains missing values.")
    if not set(df["Type"]) <= {"L", "M", "H"}:
        raise ValueError("Type must contain only L, M or H.")
    for raw_name, name in RENAME_COLUMNS.items():
        if name in NUMERIC_FEATURES and not pd.api.types.is_numeric_dtype(df[raw_name]):
            raise ValueError(f"{raw_name} must be numeric.")
    if not set(df["Machine failure"]) <= {0, 1}:
        raise ValueError("Machine failure must contain only 0 or 1.")


def load_data(path=RAW_DATA_PATH):
    """Return the validated dataset with short column names."""
    df = pd.read_csv(download_data(path))
    validate_schema(df)
    if len(df) != EXPECTED_ROWS or df["Machine failure"].sum() != EXPECTED_FAILURES:
        raise ValueError("Row or failure count differs from the documented dataset.")
    return df.rename(columns=RENAME_COLUMNS)


def check_no_leakage(X):
    """Raise ValueError unless X contains exactly the allowed predictors."""
    leaked = sorted(set(X.columns) & set(LEAKAGE_COLUMNS))
    if leaked:
        raise ValueError(f"Leakage columns found among predictors: {leaked}")
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Predictors must be exactly {FEATURE_COLUMNS}, got {list(X.columns)}")


def get_features_target(df):
    """Separate the allowed predictors X from the target y."""
    X = df[FEATURE_COLUMNS].copy()
    check_no_leakage(X)
    return X, df[TARGET]


def split_data(df, seed=SEED):
    """Stratified 70/15/15 split. Returns three DataFrames (train, validation, test)."""
    # Step 1: 70% train, 30% temporary. Step 2: cut the 30% into two equal halves.
    train, temporary = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=seed
    )
    validation, test = train_test_split(
        temporary, test_size=0.50, stratify=temporary[TARGET], random_state=seed
    )
    return train, validation, test


def save_split(train, validation, test, path=SPLIT_PATH):
    """Save row indices so that the exact split can be checked later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = {
        "seed": SEED,
        "train": train.index.tolist(),
        "validation": validation.index.tolist(),
        "test": test.index.tolist(),
    }
    path.write_text(json.dumps(indices), encoding="utf-8")


if __name__ == "__main__":
    data = load_data()
    parts = split_data(data)
    save_split(*parts)
    print(f"Dataset: {len(data)} rows, {data[TARGET].sum()} failures ({data[TARGET].mean():.2%})")
    for part_name, part in zip(["train", "validation", "test"], parts):
        print(f"{part_name:>10}: {len(part)} rows, {part[TARGET].sum()} failures")
