# PredictOps

Industrial failure-risk classification, from raw data to a tested local prediction API.

PredictOps scores the risk of machine failure from six sensor and product inputs, compares four
models, and turns the score into an inspection recommendation using explicit error costs.

> **Scope.** The dataset is synthetic, and each label describes the *current* observation, not a
> future failure. This is a prototype inspired by predictive maintenance, not a validated
> forecasting or safety system. Costs and drift scenarios are illustrative assumptions.

## Architecture

```text
UCI dataset (CSV)
   |  src/data_loader.py     download, checksum, schema check, leakage guard
   v
stratified split: 70% train / 15% validation / 15% test
   |
   |  src/train.py           compare and tune 4 models on train (5-fold CV),
   |                         choose model and threshold on validation
   |                         --> MLflow (local experiment tracking)
   v
frozen artifact: models/pipeline.joblib + models/metadata.json
   |
   +--> src/evaluate.py      one final measurement on the test set
   +--> src/explain.py       SHAP explanations
   +--> monitoring/          simulated data drift and concept drift
   +--> api/ (FastAPI)       /predict, /predict-batch --> Docker image
   +--> dashboard.py         optional Streamlit demo
```

The artifact is one scikit-learn Pipeline (feature engineering, encoding, model), so training and
the API apply exactly the same preprocessing.

## Results

Validation set (1,500 rows, 51 failures), default settings, raw inputs, threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 | AP | ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy | 0.966 | 0.000 | 0.000 | 0.000 | 0.034 | 0.500 |
| Logistic regression | 0.968 | 0.636 | 0.137 | 0.226 | 0.384 | 0.862 |
| Random Forest | 0.980 | 0.839 | 0.510 | 0.634 | 0.733 | 0.970 |
| XGBoost | 0.983 | 0.791 | 0.667 | 0.723 | 0.743 | 0.980 |

Selected: a tuned Random Forest with three engineered features (validation AP 0.910,
cross-validation AP 0.893 ± 0.047). Once frozen, it was scored on the **test set**
(1,500 rows, 51 failures):

| Threshold | Precision | Recall | F1 | AP | ROC-AUC | FP | FN | Error cost |
|---|---|---|---|---|---|---|---|---|
| 0.5 (default) | 1.000 | 0.843 | 0.915 | 0.917 | 0.989 | 0 | 8 | EUR 40,000 |
| **0.03 (selected on validation)** | 0.310 | 0.941 | 0.466 | 0.917 | 0.989 | 107 | 3 | EUR 25,700 |

- The 95% bootstrap interval for test AP is 0.843 to 0.973: with 51 failures, uncertainty is large.
- The cost-based threshold lowers precision on purpose: about two alarms in three are false.

Full tables: [reports/results.md](reports/results.md). Model explanations:
[reports/explanations.md](reports/explanations.md). Drift simulation:
[reports/drift_report.md](reports/drift_report.md).

## Limitations

- **Simulated data.** Scores are optimistic compared with real machines: the simulator's documented
  failure rules use quantities close to the engineered features.
- **No prediction horizon.** The model recognises risky states; it does not forecast failures.
- **Few failures.** 51 in the test set, so every estimate is uncertain.
- **Validation used twice**, for the model and the threshold. Its cost (EUR 19,900) was therefore
  more optimistic than the test cost (EUR 25,700).
- **Sensitive to row order.** Training on early rows and scoring late ones gives AP 0.762.
- **Sensitive to drift.** Warming both temperatures by 3 K raises flagged rows from 9.9% to 44.3%,
  although their difference, which drives heat failures in the simulator, is unchanged.
- **Partly random failures.** All three missed test failures are tool-wear failures.
- **Local prototype.** The API has no authentication, HTTPS or rate limiting.

## Install

Requires Python 3.12. From the project folder, in PowerShell:

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`. For the notebook, training and
evaluation only, install `requirements-core.txt` instead; everything optional is then skipped.

## Run

Run these in order. Training takes a few minutes on a laptop CPU.

| Step | Command | Output |
|---|---|---|
| 1. Data | `python -m src.data_loader` | `data/raw/`, split indices |
| 2. Notebook | `jupyter lab notebooks/01_core_ml.ipynb` | the whole story in plain code |
| 3. Train | `python -m src.train` | `models/`, MLflow runs, `reports/figures/` |
| 4. Final test | `python -m src.evaluate` | `reports/results.md` |
| 5. Explain | `python -m src.explain` | `reports/explanations.md` |
| 6. Drift | `python -m monitoring.drift_report` | `reports/drift_report.md` |
| Tests | `python -m pytest` | no download or training needed |
| Experiments | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | http://127.0.0.1:5000 |
| Dashboard | `streamlit run dashboard.py` | http://localhost:8501 |

## API

```powershell
uvicorn api.main:app --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs. In a second terminal:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@data/sample_observation.json"
```

Measured response:

```json
{"risk_score": 0.0025507926657968964, "decision_threshold": 0.03, "failure_prediction": false,
 "recommendation": "No inspection needed", "model_version": "1.0"}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | 200 when the model is loaded, 503 otherwise |
| `GET /model-info` | version, model type, threshold, validation metrics |
| `POST /predict` | one observation |
| `POST /predict-batch` | 1 to 1,000 observations: `{"observations": [...]}` |

The field is called `risk_score`, not probability, because the served score is not calibrated.
Invalid inputs get a 422 response that names the faulty field.

### Docker

Train first (the image contains the saved model), start Docker Desktop, then:

```powershell
docker build -t predictops:1.0 .
```

```powershell
docker run --rm -p 8000:8000 predictops:1.0
```

## Project map

| File | Role |
|---|---|
| `notebooks/01_core_ml.ipynb` | Version 1: exploration, baselines, threshold, error analysis |
| `src/config.py` | paths, seed, column names, costs |
| `src/data_loader.py` | download, schema validation, leakage guard, 70/15/15 split |
| `src/features.py` | three engineered features |
| `src/preprocessing.py` | encoding, scaling and model in one Pipeline |
| `src/train.py` | comparison, tuning, selection, threshold, saving, MLflow |
| `src/threshold.py` | error cost and threshold selection |
| `src/evaluate.py` | metrics, final test, `results.md` |
| `src/explain.py` | SHAP explanations |
| `src/plots.py` | figures, generated locally and not committed |
| `api/` | FastAPI service and input validation |
| `monitoring/drift_report.py` | simulated data drift and concept drift |
| `tests/` | automated tests on small invented data |

## Retraining strategy (documented, not automated)

1. **Collect** real outcomes: what did each inspection find? Inspect a few unflagged machines too,
   otherwise missed failures stay invisible.
2. **Trigger** a review when labelled recall or cost degrades, when an input drifts for several
   batches, or on a fixed schedule. Drift alone is a reason to investigate, not to retrain.
3. **Retrain** with the same scripts on recent data, keeping the newest period as the test set.
4. **Compare** old and new models on that same recent test set, with the same costs.
5. **Release** a new `MODEL_VERSION` only if it is better, and keep the old files for rollback.

## Reproducibility and safety

- Seed 42 everywhere, pinned versions, and a SHA-256 check on the dataset. A clean install with
  the core requirements reproduced `results.md` exactly on the development machine; another
  system or library version may give slightly different numbers.
- `joblib.load` can execute code hidden in a file. Only load models you trained yourself.
- The GitHub Actions workflow is included but runs only once the project is pushed to GitHub.

## Credits

Data: AI4I 2020 Predictive Maintenance Dataset, UCI,
[doi.org/10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), CC BY 4.0.
