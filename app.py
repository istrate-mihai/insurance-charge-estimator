"""
app.py

FastAPI service for the medical insurance charges model.

Endpoints:
  GET  /            -> HTML form UI
  POST /predict      -> JSON API, returns predicted charge
  GET  /health        -> liveness check

Run: uvicorn app:app --host 0.0.0.0 --port 8000
"""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

MODEL_PATH = Path(__file__).parent / "model" / "medical_insurance_charges.pkl"

app = FastAPI(
    title="Medical Insurance Charges Predictor",
    description="Predicts annual medical insurance charges from patient attributes.",
    version="1.0.0",
)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

# Loaded once at startup, not per-request — this is the single biggest
# performance mistake in ML services: reloading a pickle on every call.
model = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run train_model.py first."
        )
    model = joblib.load(MODEL_PATH)


class PatientInput(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Age in years")
    sex: Literal["male", "female"]
    bmi: float = Field(..., ge=10.0, le=60.0, description="Body mass index")
    children: int = Field(..., ge=0, le=10, description="Number of dependents")
    smoker: Literal["yes", "no"]
    region: Literal["northeast", "northwest", "southeast", "southwest"]

    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "sex": "male",
                "bmi": 28.5,
                "children": 2,
                "smoker": "no",
                "region": "northeast",
            }
        }


class PredictionOutput(BaseModel):
    predicted_charges: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/", response_class=HTMLResponse)
def form(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict", response_model=PredictionOutput)
def predict(patient: PatientInput) -> PredictionOutput:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Single-row DataFrame with the exact column names/order the
    # ColumnTransformer was fit on — a dict->DataFrame mismatch here
    # (wrong column name, wrong dtype) is the most common serving bug.
    input_df = pd.DataFrame([patient.model_dump()])

    try:
        prediction = model.predict(input_df)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return PredictionOutput(predicted_charges=round(float(prediction), 2))
