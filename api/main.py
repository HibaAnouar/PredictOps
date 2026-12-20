"""Local prediction service.

Run:  uvicorn api.main:app --port 8000      then open http://127.0.0.1:8000/docs
"""

import json
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import BatchRequest, BatchResponse, Observation, Prediction
from src.config import FEATURE_COLUMNS, METADATA_PATH, MODEL_PATH


@asynccontextmanager
async def lifespan(app):
    """Runs once at startup: load the saved model. Nothing is trained here."""
    app.state.pipeline = None
    app.state.metadata = None
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        app.state.pipeline = joblib.load(MODEL_PATH)  # trusted local file only
        app.state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    yield


app = FastAPI(
    title="PredictOps",
    description="Failure-risk classification prototype (synthetic data, not operational advice).",
    lifespan=lifespan,
)


def require_model(request):
    """Return (pipeline, metadata), or answer 503 if the model was never trained."""
    if request.app.state.pipeline is None:
        raise HTTPException(503, "Model artifact not found. Run `python -m src.train` first.")
    return request.app.state.pipeline, request.app.state.metadata


def predict(observations, pipeline, metadata):
    """Score a list of observations and apply the frozen decision threshold."""
    X = pd.DataFrame([item.model_dump() for item in observations])[FEATURE_COLUMNS]
    threshold = metadata["decision_threshold"]
    predictions = []
    for score in pipeline.predict_proba(X)[:, 1]:
        flagged = bool(score >= threshold)
        predictions.append(
            Prediction(
                risk_score=float(score),
                decision_threshold=threshold,
                failure_prediction=flagged,
                recommendation="Inspection recommended" if flagged else "No inspection needed",
                model_version=metadata["model_version"],
            )
        )
    return predictions


@app.get("/health")
def health(request: Request):
    require_model(request)
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    _, metadata = require_model(request)
    return metadata


@app.post("/predict", response_model=Prediction)
def predict_one(observation: Observation, request: Request):
    return predict([observation], *require_model(request))[0]


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    predictions = predict(batch.observations, *require_model(request))
    flagged = sum(item.failure_prediction for item in predictions)
    return BatchResponse(predictions=predictions, count=len(predictions), flagged=flagged)
