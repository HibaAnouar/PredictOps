"""Compare, tune and select models, choose a threshold, and save the frozen pipeline.

Run:  python -m src.train              (add --no-mlflow to skip experiment tracking)

The test set is never used here. It is only opened by `python -m src.evaluate`.
"""

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from xgboost import XGBClassifier

from src import plots
from src.config import (
    COST_FN,
    COST_FP,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    REPORTS_DIR,
    ROOT,
    SEED,
)
from src.data_loader import file_sha256, get_features_target, load_data, save_split, split_data
from src.evaluate import compute_metrics, confusion_array
from src.preprocessing import build_pipeline
from src.threshold import cost_table, select_threshold, sensitivity_analysis

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
N_JOBS = -1  # use all CPU cores


def logistic(**params):
    return LogisticRegression(max_iter=2000, random_state=SEED, **params)


def forest(**params):
    return RandomForestClassifier(**{"n_estimators": 200, "random_state": SEED, **params})


def boosting(**params):
    return XGBClassifier(**{"n_estimators": 200, "random_state": SEED, "n_jobs": 1, **params})


def assess(name, pipeline, X_train, y_train, X_val, y_val):
    """Cross-validate on train, refit on all of train, then score validation at t = 0.5."""
    folds = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=CV,
        scoring=["average_precision", "roc_auc"],
        n_jobs=N_JOBS,
    )
    fitted = clone(pipeline).fit(X_train, y_train)
    metrics = compute_metrics(y_val, fitted.predict_proba(X_val)[:, 1], threshold=0.5)
    result = {
        "model": name,
        "cv_ap_mean": float(folds["test_average_precision"].mean()),
        "cv_ap_std": float(folds["test_average_precision"].std()),
        "cv_roc_auc_mean": float(folds["test_roc_auc"].mean()),
        "validation": metrics,
    }
    print(
        f"{name:<28} CV AP {result['cv_ap_mean']:.3f} +/- {result['cv_ap_std']:.3f}"
        f" | validation AP {metrics['average_precision']:.3f}"
    )
    return fitted, result


def default_pipelines(pos_weight):
    """Unweighted models, class-weighted models, and engineered-feature versions."""
    return {
        "Dummy": build_pipeline(DummyClassifier(strategy="prior")),
        "Logistic": build_pipeline(logistic(), scale=True),
        "Random Forest": build_pipeline(forest()),
        "XGBoost": build_pipeline(boosting()),
        "Logistic, weighted": build_pipeline(logistic(class_weight="balanced"), scale=True),
        "Random Forest, weighted": build_pipeline(forest(class_weight="balanced")),
        "XGBoost, weighted": build_pipeline(boosting(scale_pos_weight=pos_weight)),
        "Logistic, engineered": build_pipeline(logistic(), engineered=True, scale=True),
        "Random Forest, engineered": build_pipeline(forest(), engineered=True),
        "XGBoost, engineered": build_pipeline(boosting(), engineered=True),
    }


def make_searches(engineered, pos_weight):
    """Modest hyperparameter searches, scored by Average Precision."""
    common = {"scoring": "average_precision", "cv": CV, "n_jobs": N_JOBS}
    randomized = {**common, "n_iter": 15, "random_state": SEED}
    return {
        "Logistic": GridSearchCV(
            build_pipeline(logistic(), engineered["Logistic"], scale=True),
            # alpha is the regularization strength: alpha = 1 / C (C is the older name).
            {
                "model__alpha": [0.01, 0.1, 1, 10, 100],
                "model__class_weight": [None, "balanced"],
            },
            **common,
        ),
        "Random Forest": RandomizedSearchCV(
            build_pipeline(forest(), engineered["Random Forest"]),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 8, 15],
                "model__min_samples_leaf": [1, 2, 5],
                "model__class_weight": [None, "balanced"],
            },
            **randomized,
        ),
        "XGBoost": RandomizedSearchCV(
            build_pipeline(boosting(), engineered["XGBoost"]),
            {
                "model__learning_rate": [0.03, 0.1, 0.3],
                "model__max_depth": [3, 4, 6],
                "model__n_estimators": [100, 200, 400],
                "model__scale_pos_weight": [1, 5, pos_weight],
            },
            **randomized,
        ),
    }


def compare_calibration(pipeline, X_train, y_train, X_val, y_val, raw_scores):
    """Brier scores of raw and calibrated scores. Calibrators only see training folds."""
    scores = {"raw model": raw_scores}
    for method in ["sigmoid", "isotonic"]:
        calibrated = CalibratedClassifierCV(clone(pipeline), method=method, cv=CV)
        scores[method] = calibrated.fit(X_train, y_train).predict_proba(X_val)[:, 1]
    plots.plot_calibration(y_val, scores)
    brier = {name: float(brier_score_loss(y_val, values)) for name, values in scores.items()}
    # Reference: always predicting the training failure rate.
    constant = np.full(len(y_val), y_train.mean())
    brier["constant failure rate"] = float(brier_score_loss(y_val, constant))
    return brier


def ordered_split_check(pipeline, train, validation):
    """Train on the earliest rows, score the latest. A robustness check, not forecasting.

    Only train + validation rows are used, so the test set remains untouched.
    """
    ordered = pd.concat([train, validation]).sort_index()
    X_early, y_early = get_features_target(ordered.iloc[: len(train)])
    X_late, y_late = get_features_target(ordered.iloc[len(train) :])
    scores = clone(pipeline).fit(X_early, y_early).predict_proba(X_late)[:, 1]
    return {
        "early_rows": len(X_early),
        "late_rows": len(X_late),
        "early_failure_rate": float(y_early.mean()),
        "late_failure_rate": float(y_late.mean()),
        "late_average_precision": float(average_precision_score(y_late, scores)),
    }


def log_to_mlflow(summary, pipeline):
    """Store every run in a local SQLite database (mlflow.db) and ./mlruns."""
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed: skipping experiment tracking.")
        return
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("predictops") is None:
        mlflow.create_experiment("predictops", (ROOT / "mlruns").as_uri())
    mlflow.set_experiment("predictops")
    shared = {"seed": SEED, "dataset_sha256": summary["dataset_sha256"]}

    for result in summary["defaults"] + summary["tuned"]:
        with mlflow.start_run(run_name=result["model"]):
            mlflow.log_params(
                {
                    **shared,
                    "model_name": result["model"],
                    "engineered_features": result["engineered"],
                    "scaled": "Logistic" in result["model"],
                    **result.get("best_params", {}),
                }
            )
            mlflow.log_metrics({k: v for k, v in result.items() if k.startswith("cv_")})
            mlflow.log_metrics({f"val_{k}": v for k, v in result["validation"].items()})

    with mlflow.start_run(run_name=f"FINAL {summary['selected_model']}"):
        mlflow.log_params(
            {
                **shared,
                "model_name": summary["selected_model"],
                "cost_fn": COST_FN,
                "cost_fp": COST_FP,
                **summary["selected_params"],
            }
        )
        mlflow.log_text(str(pipeline), "pipeline.txt")
        mlflow.log_metric("selected_threshold", summary["threshold"])
        mlflow.log_metrics({f"val_{k}": v for k, v in summary["validation_selected"].items()})
        for figure in summary["figures"]:
            mlflow.log_artifact(str(plots.FIGURES_DIR / figure), "figures")
        mlflow.log_artifact(str(MODEL_PATH), "model")
        mlflow.log_artifact(str(METADATA_PATH), "model")
    print("MLflow runs saved. View: mlflow ui --backend-store-uri sqlite:///mlflow.db")


def main(use_mlflow=True):
    # 1. Data. The test part is deliberately discarded here.
    train, validation, test = split_data(load_data())
    save_split(train, validation, test)
    del test
    X_train, y_train = get_features_target(train)
    X_val, y_val = get_features_target(validation)
    pos_weight = round(float((y_train == 0).sum() / (y_train == 1).sum()), 2)

    # 2. Default settings: baselines, class weights, engineered features.
    print("\n--- Default models ---")
    defaults, default_scores = [], {}
    for name, pipeline in default_pipelines(pos_weight).items():
        fitted, result = assess(name, pipeline, X_train, y_train, X_val, y_val)
        result["engineered"] = "engineered" in name
        defaults.append(result)
        default_scores[name] = fitted.predict_proba(X_val)[:, 1]
    families = ["Logistic", "Random Forest", "XGBoost"]
    plots.plot_pr_and_roc(
        y_val,
        {name: default_scores[name] for name in families + ["Dummy"]},
        "defaults_validation",
        "Default models, raw inputs (validation)",
    )

    # 3. Keep engineered features for a model only if they improve its cross-validated AP.
    cv_ap = {result["model"]: result["cv_ap_mean"] for result in defaults}
    engineered = {name: cv_ap[f"{name}, engineered"] > cv_ap[name] for name in families}

    # 4. Tune each model by cross-validation inside the training data.
    print("\n--- Tuned models ---")
    tuned, fitted_models, tuned_scores = [], {}, {}
    for name, search in make_searches(engineered, pos_weight).items():
        search.fit(X_train, y_train)
        fitted, result = assess(
            f"{name}, tuned", search.best_estimator_, X_train, y_train, X_val, y_val
        )
        result["engineered"] = engineered[name]
        result["best_params"] = search.best_params_
        tuned.append(result)
        fitted_models[result["model"]] = fitted
        tuned_scores[result["model"]] = fitted.predict_proba(X_val)[:, 1]
    plots.plot_pr_and_roc(y_val, tuned_scores, "tuned_validation", "Tuned models (validation)")

    # 5. Select the tuned model with the best validation AP.
    best = max(tuned, key=lambda result: result["validation"]["average_precision"])
    pipeline, scores = fitted_models[best["model"]], tuned_scores[best["model"]]

    # 6. Select the threshold that minimises the validation cost.
    table = cost_table(y_val, scores)
    threshold = select_threshold(table)
    at_selected = compute_metrics(y_val, scores, threshold)
    at_default = compute_metrics(y_val, scores, 0.5)
    plots.plot_cost_curve(table, threshold)
    plots.plot_confusion_matrices(
        {
            "t = 0.5 (default)": confusion_array(at_default),
            f"t = {threshold:g} (selected)": confusion_array(at_selected),
        },
        "confusion_validation",
        f"{best['model']} (validation)",
    )

    summary = {
        "dataset_sha256": file_sha256(),
        "positive_class_weight": pos_weight,
        "defaults": defaults,
        "tuned": tuned,
        "selected_model": best["model"],
        "selected_params": best["best_params"],
        "threshold": threshold,
        "validation_selected": at_selected,
        "validation_default": at_default,
        "sensitivity": sensitivity_analysis(y_val, scores).to_dict("records"),
        "brier": compare_calibration(pipeline, X_train, y_train, X_val, y_val, scores),
        "ordered_split": ordered_split_check(pipeline, train, validation),
        "figures": [
            "defaults_validation.png",
            "tuned_validation.png",
            "cost_vs_threshold.png",
            "confusion_validation.png",
            "calibration_validation.png",
        ],
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # 7. Freeze: save the whole fitted pipeline, the threshold and the metadata.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    metadata = {
        "model_version": MODEL_VERSION,
        "model_type": type(pipeline.named_steps["model"]).__name__,
        "model_name": best["model"],
        "model_params": best["best_params"],
        "engineered_features": best["engineered"],
        "decision_threshold": threshold,
        "score_is_calibrated": False,
        "input_schema": {name: str(dtype) for name, dtype in X_train.dtypes.items()},
        "feature_order": FEATURE_COLUMNS,
        "costs_eur_illustrative": {"false_negative": COST_FN, "false_positive": COST_FP},
        "validation_metrics": at_selected,
        "seed": SEED,
        "dataset_sha256": summary["dataset_sha256"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 8. Check that the reloaded pipeline gives exactly the same scores.
    reloaded = joblib.load(MODEL_PATH)
    if not np.array_equal(reloaded.predict_proba(X_val)[:, 1], scores):
        raise RuntimeError("Predictions changed after saving and reloading the model.")

    print(f"\nSelected: {best['model']} {best['best_params']}")
    print(f"Threshold {threshold:g}: validation cost EUR {at_selected['cost_eur']:,}")
    print(f"Threshold 0.5: validation cost EUR {at_default['cost_eur']:,}")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} (reload check passed)")

    if use_mlflow:
        log_to_mlflow(summary, pipeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-mlflow", action="store_true", help="skip experiment tracking")
    main(use_mlflow=not parser.parse_args().no_mlflow)
