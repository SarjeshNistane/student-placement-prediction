"""FastAPI inference service & web dashboard for Student Placement Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import BASE_DIR, FIGURES_DIR, METRICS_DIR, MODEL_METADATA_PATH, MODEL_PATH
from src.feature_engineering import engineer_features

WEB_DIR = BASE_DIR / "web"

app = FastAPI(
    title="Student Placement Prediction API",
    description="Predicts campus placement outcomes from academic performance, skills, internships, and projects.",
    version="1.0.0",
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class StudentProfile(BaseModel):
    IQ: int = Field(..., ge=40, le=160, example=115)
    Prev_Sem_Result: float = Field(..., ge=0.0, le=10.0, example=8.2)
    CGPA: float = Field(..., ge=0.0, le=10.0, example=8.6)
    Academic_Performance: int = Field(..., ge=0, le=10, example=8)
    Internship_Experience: Literal["Yes", "No"] = Field(..., example="Yes")
    Extra_Curricular_Score: int = Field(..., ge=0, le=10, example=7)
    Communication_Skills: int = Field(..., ge=0, le=10, example=8)
    Projects_Completed: int = Field(..., ge=0, le=20, example=3)


class PredictionResponse(BaseModel):
    prediction: Literal["Placed", "Not Placed"]
    probability: float = Field(..., description="Predicted probability percentage (0-100) for the predicted class.")
    placement_probability_pct: float
    model_used: str


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python -m src.run_pipeline` first."
        )
    model = joblib.load(MODEL_PATH)
    metadata = _load_json(MODEL_METADATA_PATH)
    return model, metadata


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found at web/index.html")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model_ready": str(MODEL_PATH.exists()).lower()}


@app.get("/model-info")
def model_info() -> dict:
    _, metadata = _load_artifacts()
    if not metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found. Run the training pipeline first.")
    return metadata


@app.get("/dashboard-data")
def dashboard_data() -> dict:
    comparison = _load_json(METRICS_DIR / "model_comparison.json")
    eda = _load_json(METRICS_DIR / "eda_summary.json")
    quality = _load_json(METRICS_DIR / "data_quality_report.json")
    if not comparison:
        raise HTTPException(status_code=404, detail="Metrics not found. Run `python -m src.run_pipeline` first.")

    figures = []
    if FIGURES_DIR.exists():
        figures = [p.name for p in sorted(FIGURES_DIR.glob("*.png"))]

    return {
        "comparison": comparison,
        "eda": eda,
        "quality": quality,
        "figures": figures,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_placement(student: StudentProfile) -> PredictionResponse:
    try:
        model, metadata = _load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    input_df = pd.DataFrame([student.model_dump()])
    features = engineer_features(input_df)

    proba_placed = float(model.predict_proba(features)[0, 1])
    is_placed = proba_placed >= 0.5
    prediction = "Placed" if is_placed else "Not Placed"
    probability = proba_placed if is_placed else (1.0 - proba_placed)

    return PredictionResponse(
        prediction=prediction,
        probability=round(probability * 100.0, 2),
        placement_probability_pct=round(proba_placed * 100.0, 2),
        model_used=metadata.get("best_model_name", "Unknown"),
    )
