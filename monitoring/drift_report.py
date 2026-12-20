"""Compare simulated incoming batches with the training data.

Run:  python -m monitoring.drift_report      (after python -m src.train)

Data drift    = the inputs change:            P(X) changes.
Concept drift = the input -> failure link changes: P(y | X) changes.
Input monitoring can see the first one only. All scenarios below are invented.
"""

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.config import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    SEED,
)
from src.data_loader import get_features_target, load_data, split_data
from src.evaluate import compute_metrics, markdown_table
from src.features import add_engineered_features

# Drift is flagged only if the change is both statistically clear and large enough.
P_VALUE_LIMIT = 0.01
PSI_LIMIT = 0.10

# Same plausibility limits as api/schemas.py.
VALID_RANGES = {
    "air_temperature": (250, 350),
    "process_temperature": (250, 400),
    "rotational_speed": (0, 5000),
    "torque": (0, 200),
    "tool_wear": (0, 500),
}


def population_stability_index(reference, current, bins=10):
    """PSI = sum((cur% - ref%) * ln(cur% / ref%)) over bins holding 10% of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def count_bad_rows(X):
    """Return (rows with a missing value, rows with an out-of-range or unknown value)."""
    missing = X.isna().any(axis=1)
    invalid = X["product_type"].notna() & ~X["product_type"].isin(["L", "M", "H"])
    for name, (low, high) in VALID_RANGES.items():
        invalid |= (X[name] < low) | (X[name] > high)
    return missing, invalid


def input_drift(reference, current):
    """One row per input: Kolmogorov-Smirnov + PSI for numbers, chi-squared for the type."""
    rows = []
    for name in NUMERIC_FEATURES:
        p_value = float(ks_2samp(reference[name], current[name]).pvalue)
        psi = population_stability_index(reference[name], current[name])
        rows.append(
            {
                "feature": name,
                "p_value": p_value,
                "psi": psi,
                "drift": p_value < P_VALUE_LIMIT and psi > PSI_LIMIT,
            }
        )
    counts = pd.DataFrame(
        {
            "reference": reference["product_type"].value_counts(),
            "current": current["product_type"].value_counts(),
        }
    ).fillna(0)
    p_value = float(chi2_contingency(counts).pvalue)
    rows.append(
        {"feature": "product_type", "p_value": p_value, "psi": None, "drift": p_value < P_VALUE_LIMIT}
    )
    return rows


def make_scenarios(X, y):
    """Return {name: (inputs, labels or None)}.

    After shifting inputs the recorded labels no longer apply, so they are set to None.
    """
    rng = np.random.default_rng(SEED)

    hot = X.copy()
    hot["air_temperature"] += 3
    hot["process_temperature"] += 3

    torque = X.copy()
    torque["torque"] *= 1.2

    wear = X.copy()
    wear["tool_wear"] += 40

    broken = X.astype({name: float for name in NUMERIC_FEATURES})
    chosen = rng.choice(len(X), size=90, replace=False)
    broken.iloc[chosen[:60], broken.columns.get_loc("torque")] = np.nan  # dead sensor
    broken.iloc[chosen[60:], broken.columns.get_loc("air_temperature")] -= 273.15  # Celsius

    # Identical inputs, but machines now also fail at a strain that used to be safe.
    strain = add_engineered_features(X)["strain_proxy"]
    new_rule = ((y == 1) | (strain > 9000)).astype(int)

    return {
        "no change (control)": (X, y),
        "hotter workshop (+3 K)": (hot, None),
        "torque +20%": (torque, None),
        "tool wear +40 min": (wear, None),
        "broken sensors": (broken, None),
        "concept drift (weaker tools)": (X, new_rule),
    }


def analyse_batch(X, y, reference, reference_scores, pipeline, threshold):
    """Check data quality, then inputs, then scores, then performance if labels exist."""
    missing, invalid = count_bad_rows(X)
    clean = X[~missing & ~invalid]  # the API would reject the other rows
    scores = pipeline.predict_proba(clean)[:, 1]
    report = {
        "rows": len(X),
        "missing": int(missing.sum()),
        "invalid": int(invalid.sum()),
        "inputs": input_drift(reference, clean),
        "mean_score": float(scores.mean()),
        "score_p_value": float(ks_2samp(reference_scores, scores).pvalue),
        "flagged_fraction": float((scores >= threshold).mean()),
        "performance": None,
    }
    if y is not None:
        report["performance"] = compute_metrics(y.loc[clean.index], scores, threshold)
    return report


def write_report(reports, threshold):
    rows, details = [], ""
    for name, report in reports.items():
        drifted = [row["feature"] for row in report["inputs"] if row["drift"]]
        performance = report["performance"]
        rows.append(
            {
                "name": name,
                "bad": f"{report['missing']} / {report['invalid']}",
                "drifted": ", ".join(drifted) or "none",
                "mean_score": report["mean_score"],
                "score_p": f"{report['score_p_value']:.2g}",
                "flagged": f"{report['flagged_fraction']:.1%}",
                "recall": performance["recall"] if performance else "no labels",
                "ap": performance["average_precision"] if performance else "no labels",
            }
        )
        inputs = [
            {
                **row,
                "p_value": f"{row['p_value']:.2g}",
                "psi": "n/a" if row["psi"] is None else f"{row['psi']:.3f}",
                "drift": "YES" if row["drift"] else "no",
            }
            for row in report["inputs"]
        ]
        table = markdown_table(
            inputs, {"feature": "Input", "p_value": "p-value", "psi": "PSI", "drift": "Drift"}
        )
        details += f"\n### {name}\n\n{table}\n"

    summary = markdown_table(
        rows,
        {
            "name": "Simulated batch",
            "bad": "Missing / invalid rows",
            "drifted": "Drifted inputs",
            "mean_score": "Mean score",
            "score_p": "Score KS p-value",
            "flagged": "Flagged",
            "recall": "Recall",
            "ap": "AP",
        },
    )
    text = f"""# Simulated drift report

Generated by `python -m monitoring.drift_report`. **Every scenario is invented.**
Reference: the training inputs. Incoming batches: modified copies of the validation set
(1,500 rows). Decision threshold: {threshold:g}. An input is flagged when its
Kolmogorov-Smirnov p-value is below {P_VALUE_LIMIT} **and** its PSI is above {PSI_LIMIT}
(product type: chi-squared p-value only).

{summary}

## How to read this

- **Data drift** (temperature, torque and wear batches): the inputs moved. This alone does not
  prove that accuracy fell; that needs new labels, which these batches do not have.
- **Concept drift** (last batch): the inputs are *identical* to the control, so every input and
  score check stays silent, yet recall falls because the meaning of the inputs changed.
  Only fresh labels reveal it.
- Reference *scores* come from rows the model was trained on, where it is overconfident. The
  score p-value can therefore be small even for the control: compare batches with the control.

## Details per batch
{details}"""
    (REPORTS_DIR / "drift_report.md").write_text(text, encoding="utf-8")


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)
    threshold = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["decision_threshold"]

    train, validation, _ = split_data(load_data())
    reference = train[FEATURE_COLUMNS]
    reference_scores = pipeline.predict_proba(reference)[:, 1]
    reports = {
        name: analyse_batch(X, y, reference, reference_scores, pipeline, threshold)
        for name, (X, y) in make_scenarios(*get_features_target(validation)).items()
    }
    write_report(reports, threshold)
    for name, report in reports.items():
        drifted = [row["feature"] for row in report["inputs"] if row["drift"]]
        print(f"{name:<30} flagged {report['flagged_fraction']:.1%}  drift: {drifted or 'none'}")
    print("Wrote reports/drift_report.md")


if __name__ == "__main__":
    main()
