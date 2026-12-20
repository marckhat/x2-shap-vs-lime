"""Inference service: /predict and /explain for the @champion model in the MLflow registry.

Run:  uvicorn x2.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import time
from enum import Enum
from threading import Lock

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from .config import FEATURES, LIME_NUM_SAMPLES, MODEL_ALIAS, MODEL_NAME, TOP_K
from .explainers import LimeExplainer, ShapExplainer, top_k


class District(BaseModel):
    MedInc: float = Field(..., description="median income in block group ($10k)", examples=[8.33])
    HouseAge: float = Field(..., description="median house age (years)", examples=[41.0])
    AveRooms: float = Field(..., description="average rooms per household", examples=[6.98])
    AveBedrms: float = Field(..., description="average bedrooms per household", examples=[1.02])
    Population: float = Field(..., description="block group population", examples=[322.0])
    AveOccup: float = Field(..., description="average household members", examples=[2.56])
    Latitude: float = Field(..., examples=[37.88])
    Longitude: float = Field(..., examples=[-122.23])

    def to_array(self) -> np.ndarray:
        return np.array([[getattr(self, f) for f in FEATURES]], dtype=float)

    def model_input(self, model):
        """A DataFrame if the model was fitted with column names (no sklearn warning), else an array."""
        x = self.to_array()
        return pd.DataFrame(x, columns=FEATURES) if hasattr(model, "feature_names_in_") else x


class Method(str, Enum):
    shap = "shap"
    lime = "lime"


class Contribution(BaseModel):
    feature: str
    value: float
    contribution: float
    condition: str | None = None   # LIME only: the bin the weight refers to


class Explanation(BaseModel):
    method: Method
    model_name: str
    model_version: str
    prediction: float                       # $100k
    base_value: float | None = None         # SHAP: mean prediction; LIME: intercept of the local model
    contributions: list[Contribution]       # sorted by |contribution|, largest first
    top3: list[str]
    additivity_error: float | None = None   # SHAP: |base + sum(contributions) - prediction|
    local_prediction: float | None = None   # LIME: prediction of the local linear model
    local_r2: float | None = None           # LIME: fit of the local linear model
    seed: int | None = None
    compute_ms: float


class _State:
    """Model and explainers, loaded on first use so the API can start before training has run."""

    def __init__(self):
        self.lock = Lock()
        self.loaded = False

    def load(self):
        with self.lock:
            if self.loaded:
                return
            client = MlflowClient()
            mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            self.version = str(mv.version)
            self.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
            bg = mlflow.artifacts.download_artifacts(
                run_id=mv.run_id, artifact_path="explainer/lime_training_data.npy")
            self.shap = ShapExplainer(self.model)
            self.lime = LimeExplainer(self.model, np.load(bg))
            self.loaded = True

    def ensure(self):
        if not self.loaded:
            try:
                self.load()
            except Exception as exc:  # registry not ready, no @champion yet, ...
                raise HTTPException(503, f"model {MODEL_NAME}@{MODEL_ALIAS} not available: {exc}")


state = _State()
app = FastAPI(title="X2 - SHAP vs LIME explanations", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state.loaded,
            "model": f"{MODEL_NAME}@{MODEL_ALIAS}", "version": getattr(state, "version", None)}


@app.post("/reload")
def reload():
    """Pick up a new @champion after retraining."""
    state.loaded = False
    state.ensure()
    return health()


@app.post("/predict")
def predict(d: District):
    state.ensure()
    return {"prediction": float(state.model.predict(d.model_input(state.model))[0]),
            "unit": "$100k", "model_version": state.version}


@app.post("/explain", response_model=Explanation)
def explain(
    d: District,
    method: Method = Query(Method.shap, description="shap (default) or lime"),
    seed: int = Query(0, description="LIME only: random seed"),
    num_samples: int = Query(LIME_NUM_SAMPLES, ge=100, le=20000, description="LIME only"),
):
    state.ensure()
    x = d.to_array()
    t0 = time.perf_counter()
    pred = float(state.model.predict(d.model_input(state.model))[0])
    extra: dict = {}
    conditions: dict = {}
    if method is Method.shap:
        w = state.shap.explain(x)[0]
        base = state.shap.base_value
        extra["additivity_error"] = float(abs(base + w.sum() - pred))
    else:
        w, det = state.lime.explain_one(x[0], seed=seed, num_samples=num_samples)
        base = det["intercept"]
        conditions = det["conditions"]
        extra.update(local_prediction=det["local_prediction"], local_r2=det["score"], seed=seed)
    ms = (time.perf_counter() - t0) * 1000
    order = np.argsort(-np.abs(w), kind="stable")
    return Explanation(
        method=method, model_name=MODEL_NAME, model_version=state.version,
        prediction=pred, base_value=base,
        contributions=[Contribution(feature=FEATURES[i], value=float(x[0, i]), contribution=float(w[i]),
                                    condition=conditions.get(FEATURES[i])) for i in order],
        top3=[FEATURES[i] for i in top_k(w, TOP_K)],
        compute_ms=ms, **extra,
    )
