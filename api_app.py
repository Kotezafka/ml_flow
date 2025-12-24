
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_wine


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model.pkl"

FEATURE_NAMES = list(load_wine().feature_names)


class PredictRequest(BaseModel):
    # Пример: {"alcohol": 13.2, "malic_acid": 1.7, ...}
    features: Dict[str, float] = Field(..., description="Словарь признаков по именам")


class PredictResponse(BaseModel):
    prediction: int
    proba: list[float] | None = None


app = FastAPI(title="Wine classifier", version="1.0")


@app.on_event("startup")
def _load_model() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    app.state.model = joblib.load(MODEL_PATH)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_path": str(MODEL_PATH),
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    missing = [f for f in FEATURE_NAMES if f not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail={"missing_features": missing})

    row = {f: req.features[f] for f in FEATURE_NAMES}
    X = pd.DataFrame([row], columns=FEATURE_NAMES)

    model = app.state.model
    pred = int(model.predict(X)[0])

    proba = None
    if hasattr(model, "predict_proba"):
        try:
            p = model.predict_proba(X)[0]
            proba = [float(x) for x in p]
        except Exception:
            proba = None

    return PredictResponse(prediction=pred, proba=proba)
