"""Metrics, plus the final evaluation of the frozen model on the untouched test set.

Run:  python -m src.evaluate      (after python -m src.train)
"""

import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import plots
from src.config import (
    FAILURE_MODES,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    SEED,
    TARGET,
)
from src.data_loader import file_sha256, get_features_target, load_data, split_data
from src.threshold import error_cost


def compute_metrics(y_true, scores, threshold):
    """All metrics for one model. AP and ROC-AUC do not depend on the threshold."""
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_eur": int(error_cost(fn, fp)),
    }


def confusion_array(metrics):
    """Rebuild the 2x2 confusion matrix from a metrics dictionary."""
    return np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])


def bootstrap_interval(y_true, scores, metric, repeats=1000, seed=SEED):
    """95% interval obtained by resampling the rows with replacement."""
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    values = []
    for _ in range(repeats):
        rows = rng.integers(0, len(y_true), len(y_true))
        if y_true[rows].any():  # the metrics need at least one failure
            values.append(metric(y_true[rows], scores[rows]))
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def recall_by_failure_mode(df, flagged):
    """How many failures of each documented mode were caught.

    Failure-mode labels are used only to ANALYSE errors, never as model inputs.
    A row can have several modes, so the totals may exceed the number of failures.
    """
    failures = df[TARGET] == 1
    groups = {mode: failures & (df[mode] == 1) for mode in FAILURE_MODES}
    groups["none recorded"] = failures & (df[FAILURE_MODES].sum(axis=1) == 0)
    return [
        {"mode": mode, "failures": int(mask.sum()), "caught": int((mask & flagged).sum())}
        for mode, mask in groups.items()
    ]


def outcome_labels(y_true, flagged):
    """Label every row TP, FP, FN or TN."""
    return np.select(
        [flagged & (y_true == 1), flagged & (y_true == 0), ~flagged & (y_true == 1)],
        ["TP", "FP", "FN"],
        default="TN",
    )


def markdown_table(rows, columns):
    """Format a list of dictionaries as a Markdown table. columns = {key: header}"""

    def cell(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row[key]) for key in columns) + " |" for row in rows]
    return "\n".join(lines)


METRIC_COLUMNS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "average_precision": "AP",
    "roc_auc": "ROC-AUC",
}


def write_results(summary, test):
    """Write reports/results.md using only measured numbers."""

    def model_table(results):
        rows = [
            {
                **result["validation"],
                "model": result["model"],
                "cv": f"{result['cv_ap_mean']:.3f} ± {result['cv_ap_std']:.3f}",
            }
            for result in results
        ]
        columns = {"model": "Model", "cv": "CV AP (mean ± std)", **METRIC_COLUMNS}
        return markdown_table(rows, columns)

    decision_table = markdown_table(
        [
            {"split": "Validation", **summary["validation_default"]},
            {"split": "Validation", **summary["validation_selected"]},
            {"split": "**Test**", **test["default"]},
            {"split": "**Test**", **test["selected"]},
        ],
        {
            "split": "Split",
            "threshold": "Threshold",
            **METRIC_COLUMNS,
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "cost_eur": "Cost (EUR)",
        },
    )
    params = "\n".join(
        f"- {result['model']}: `{json.dumps(result['best_params'])}`, "
        f"engineered features: {'yes' if result['engineered'] else 'no'}"
        for result in summary["tuned"]
    )
    sensitivity_table = markdown_table(
        summary["sensitivity"],
        {
            "fn_to_fp_cost_ratio": "FN cost / FP cost",
            "threshold": "Best threshold",
            "fp": "FP",
            "fn": "FN",
            "cost_eur": "Cost (EUR)",
        },
    )
    mode_table = markdown_table(
        test["by_mode"], {"mode": "Failure mode", "failures": "Failures", "caught": "Caught"}
    )
    median_table = markdown_table(
        test["medians"],
        {"outcome": "Outcome", "rows": "Rows", **{name: name for name in NUMERIC_FEATURES}},
    )
    brier_table = markdown_table(
        [{"name": name, "value": f"{value:.4f}"} for name, value in summary["brier"].items()],
        {"name": "Scores", "value": "Brier"},
    )
    ordered = summary["ordered_split"]
    ap_low, ap_high = test["ap_interval"]
    recall_low, recall_high = test["recall_interval"]
    failures = test["selected"]["tp"] + test["selected"]["fn"]

    text = f"""# Measured results

Generated by `python -m src.evaluate`; do not edit by hand. The data is synthetic, and the
costs (EUR 5,000 per missed failure, EUR 100 per unnecessary inspection) are assumptions.

## 1. Default models

Cross-validation (CV) uses 5 stratified folds of the training set. The other columns are
measured on the validation set (1,500 rows) at threshold 0.5.

{model_table(summary["defaults"])}

## 2. Tuned models

Same protocol: validation set, threshold 0.5.

{model_table(summary["tuned"])}

{params}

Selected by validation AP: **{summary["selected_model"]}**.

## 3. Threshold and final test result

The model and the threshold were frozen before the test set was scored.

{decision_table}

95% bootstrap intervals on the test set, at the selected threshold:
AP {ap_low:.3f} to {ap_high:.3f}, recall {recall_low:.3f} to {recall_high:.3f}.
They are wide because the test set contains only {failures} failures.

### Cost-ratio sensitivity (validation)

{sensitivity_table}

## 4. Error analysis (test, selected threshold)

Failure-mode labels are used here only to understand errors; the model never sees them.
One failure may have several modes.

{mode_table}

Median inputs per outcome:

{median_table}

## 5. Calibration (validation Brier score, lower is better)

{brier_table}

The calibrators were fitted with training folds only. The served model is the raw one, so the
API calls its output a *risk score*, not a probability.

## 6. Ordered-split check

The same configuration, retrained on the first {ordered["early_rows"]:,} non-test rows in dataset
order ({ordered["early_failure_rate"]:.2%} failures) and scored on the last {ordered["late_rows"]:,}
({ordered["late_failure_rate"]:.2%} failures), gives AP {ordered["late_average_precision"]:.3f}.
Row order is not a validated time axis, so this is not a forecasting test.
"""
    (REPORTS_DIR / "results.md").write_text(text, encoding="utf-8")


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)  # only load files you created yourself
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    summary = json.loads((REPORTS_DIR / "training_summary.json").read_text(encoding="utf-8"))

    _, _, test = split_data(load_data())
    if metadata["dataset_sha256"] != file_sha256():
        raise SystemExit("The model was trained on a different dataset file.")
    X_test, y_test = get_features_target(test)
    scores = pipeline.predict_proba(X_test)[:, 1]
    threshold = metadata["decision_threshold"]
    flagged = scores >= threshold

    outcomes = outcome_labels(y_test, flagged)
    medians = [
        {"outcome": name, "rows": len(group), **group.median().round(1).astype(str).to_dict()}
        for name, group in X_test[NUMERIC_FEATURES].groupby(outcomes)
    ]
    results = {
        "default": compute_metrics(y_test, scores, 0.5),
        "selected": compute_metrics(y_test, scores, threshold),
        "ap_interval": bootstrap_interval(y_test, scores, average_precision_score),
        "recall_interval": bootstrap_interval(
            y_test, scores, lambda y, s: recall_score(y, s >= threshold)
        ),
        "by_mode": recall_by_failure_mode(test, flagged),
        "medians": medians,
    }
    (REPORTS_DIR / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plots.plot_pr_and_roc(
        y_test, {metadata["model_name"]: scores}, "final_test", "Final model (test)"
    )
    plots.plot_confusion_matrices(
        {
            "t = 0.5 (default)": confusion_array(results["default"]),
            f"t = {threshold:g} (selected)": confusion_array(results["selected"]),
        },
        "confusion_test",
        f"{metadata['model_name']} (test)",
    )
    write_results(summary, results)
    for key, value in results["selected"].items():
        print(f"{key:>18}: {value:.3f}" if isinstance(value, float) else f"{key:>18}: {value}")
    print("Wrote reports/results.md")


if __name__ == "__main__":
    main()
