"""Explain the frozen model with SHAP: globally, and for one TP, one FP and one FN.

Run:  python -m src.explain      (after python -m src.train; needs the `shap` package)

SHAP values describe how the MODEL combined its inputs. They are not causal effects.
Rows come from the validation set, so this script never touches the test set.
"""

import json

import joblib
import numpy as np
import pandas as pd
import shap

from src import plots
from src.config import METADATA_PATH, MODEL_PATH, REPORTS_DIR
from src.data_loader import get_features_target, load_data, split_data
from src.evaluate import markdown_table, outcome_labels


def transform_inputs(pipeline, X):
    """Apply every step except the model; return what the model really receives."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    return pd.DataFrame(pipeline[:-1].transform(X), columns=names, index=X.index)


def explain_rows(pipeline, X):
    """Return (transformed rows, SHAP values, base value) for the failure class."""
    rows = transform_inputs(pipeline, X)
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = np.asarray(explainer.shap_values(rows.to_numpy()))
    if values.ndim == 3:  # Random Forest: one set of values per class, keep class 1
        values = values[:, :, 1]
    base_value = float(np.ravel(explainer.expected_value)[-1])
    return rows, values, base_value


def pick_examples(outcomes, scores):
    """Row position of the median-scored TP, FP and FN: typical cases, not the best ones."""
    examples = {}
    for outcome in ["TP", "FP", "FN"]:
        positions = np.flatnonzero(outcomes == outcome)
        if len(positions):
            ordered = positions[np.argsort(scores[positions], kind="stable")]
            examples[outcome] = int(ordered[len(ordered) // 2])
    return examples


def plot_global(importance):
    """Bar chart of the mean absolute SHAP value per feature."""
    fig, ax = plots.plt.subplots(figsize=(8, 4.5))
    ordered = importance.sort_values()
    bars = ax.barh(ordered.index, ordered, color=plots.COLORS[0], height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=3, color=plots.MUTED)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean |SHAP value| (validation)", title="Global feature importance")
    return plots.save_figure(fig, "shap_global")


def plot_local(contributions, title, name):
    """Bar chart of the contributions to one prediction (red raises, blue lowers)."""
    ordered = contributions.reindex(contributions.abs().sort_values().index)
    colors = ["#ec4647" if value > 0 else "#257de0" for value in ordered]
    fig, ax = plots.plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(ordered.index, ordered, color=colors, height=0.6)
    ax.bar_label(bars, fmt="%+.3f", padding=3, color=plots.MUTED)
    ax.axvline(0, color=plots.MUTED, linewidth=1)
    ax.margins(x=0.15)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="SHAP value (right raises the score, left lowers it)", title=title)
    return plots.save_figure(fig, name)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata["model_type"] == "LogisticRegression":
        raise SystemExit("TreeExplainer needs a tree model; read model.coef_ instead.")
    # A forest's SHAP values add up to the score; XGBoost's add up to the log-odds.
    space = "log-odds" if metadata["model_type"] == "XGBClassifier" else "risk score"
    threshold = metadata["decision_threshold"]

    _, validation, _ = split_data(load_data())
    X_val, y_val = get_features_target(validation)
    scores = pipeline.predict_proba(X_val)[:, 1]
    rows, values, base_value = explain_rows(pipeline, X_val)

    # Additivity check: base value + contributions must rebuild the model output.
    rebuilt = base_value + values.sum(axis=1)
    if space == "log-odds":
        rebuilt = 1 / (1 + np.exp(-rebuilt))
    if not np.allclose(rebuilt, scores, atol=1e-3):
        raise RuntimeError("SHAP values do not add up to the model output.")

    importance = pd.Series(np.abs(values).mean(axis=0), index=rows.columns)
    plot_global(importance)
    global_table = markdown_table(
        [{"f": name, "v": float(v)} for name, v in importance.sort_values()[::-1].items()],
        {"f": "Feature", "v": "Mean absolute SHAP"},
    )
    text = f"""# SHAP explanations

Model: {metadata["model_name"]}. Data: validation set. Output space: {space}.
Base value (average model output): {base_value:.3f}. Decision threshold: {threshold:g}.

base value + sum of the SHAP values = model output (checked for every row).

**SHAP values describe the model's contributions, not causal effects.** Correlated features
(torque, rotational power, strain proxy) share credit, so read them as a group.

## Global importance

{global_table}


## Local explanations
"""
    outcomes = outcome_labels(y_val, scores >= threshold)
    for outcome, position in pick_examples(outcomes, scores).items():
        contributions = pd.Series(values[position], index=rows.columns)
        title = f"{outcome} example: risk score {scores[position]:.3f}"
        plot_local(contributions, title, f"shap_local_{outcome.lower()}")
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        local_table = markdown_table(
            [
                {"f": name, "x": f"{rows.iloc[position][name]:,.1f}", "v": f"{value:+.3f}"}
                for name, value in top.items()
            ],
            {"f": "Feature", "x": "Value", "v": "SHAP"},
        )
        text += f"""
### {title} (dataset row {rows.index[position]})

{local_table}

"""
    (REPORTS_DIR / "explanations.md").write_text(text, encoding="utf-8")
    print("Wrote reports/explanations.md")


if __name__ == "__main__":
    main()
