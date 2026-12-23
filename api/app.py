"""FastAPI inference service & web dashboard for PlacementIQ.

Supports genuine multi-model routing (logistic_regression, decision_tree, random_forest),
calibrated probabilities, SHAP explanations, CSV batch prediction, and data-drift monitoring.
"""

from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    ALLOWED_MODEL_IDS,
    BASE_DIR,
    CLEANED_DATA_PATH,
    DOMAIN_BOUNDS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    MODELS_REGISTRY_PATH,
    MODEL_METADATA_PATH,
    MODEL_REGISTRY,
    MODEL_VERSION,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
)
from src.feature_engineering import BASE_INPUT_COLS, ENGINEERED_FEATURE_COLS, engineer_features
from src.monitoring import compare_distributions

# Lazily loaded on first /explain call so SHAP & Matplotlib do not slow boot or inflate RAM.
explain_single_prediction: Any = None


def _get_explain_fn() -> Any:
    if explain_single_prediction is not None:
        return explain_single_prediction
    from src.explainability import explain_single_prediction as _fn

    return _fn

WEB_DIR = BASE_DIR / "web"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB cap for CSV uploads.
MAX_BATCH_ROWS = 5000

SYNTHETIC_NOTICE = (
    "Synthetic student data used for educational/experimental purposes only; "
    "outputs are not real-world placement probabilities."
)

# Configurable CORS origins via ALLOWED_ORIGINS env var (comma-separated).
_default_origins = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "https://sarjeshnistane.github.io",
]
_env_origins = os.getenv("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [o.strip() for o in _env_origins.split(",") if o.strip()] or _default_origins

app = FastAPI(
    title="PlacementIQ — Student Placement Prediction API",
    description=(
        "Predicts synthetic campus placement outcomes using calibrated scikit-learn pipelines, "
        "with multi-model routing, SHAP explanations, CSV batch prediction, and drift monitoring."
    ),
    version=MODEL_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
if REPORTS_DIR.exists():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")


class StudentProfile(BaseModel):
    IQ: int = Field(..., ge=40, le=160, json_schema_extra={"example": 115})
    Prev_Sem_Result: float = Field(..., ge=0.0, le=10.0, json_schema_extra={"example": 8.2})
    CGPA: float = Field(..., ge=0.0, le=10.0, json_schema_extra={"example": 8.6})
    Academic_Performance: int = Field(..., ge=0, le=10, json_schema_extra={"example": 8})
    Internship_Experience: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "Yes"})
    Extra_Curricular_Score: int = Field(..., ge=0, le=10, json_schema_extra={"example": 7})
    Communication_Skills: int = Field(..., ge=0, le=10, json_schema_extra={"example": 8})
    Projects_Completed: int = Field(..., ge=0, le=20, json_schema_extra={"example": 3})
    model: str | None = Field(
        default=None,
        description="Optional model identifier: logistic_regression, decision_tree, or random_forest.",
        json_schema_extra={"example": "random_forest"},
    )


class PredictionResponse(BaseModel):
    prediction: Literal["Placed", "Not Placed"]
    probability: float = Field(..., description="Calibrated probability percentage (0-100) for the predicted class.")
    placement_probability_pct: float = Field(..., description="Calibrated probability percentage (0-100) of Placed.")
    model: str = Field(..., description="Alias of model_id.")
    model_id: str
    model_used: str
    model_version: str
    calibration_method: str
    calibration_status: str
    execution_mode: str
    dataset_type: str
    synthetic_data_notice: str


@lru_cache(maxsize=32)
def _load_json_cached(path_str: str, mtime: float) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _load_json_cached(str(path), path.stat().st_mtime)


def _resolve_model_id(requested: str | None, registry: dict[str, Any] | None = None) -> str:
    reg = registry if registry is not None else _load_json(MODELS_REGISTRY_PATH)
    default_id = reg.get("best_model_id", "random_forest")
    if requested is None or requested == "":
        return default_id
    normalized = requested.strip().lower()
    if normalized not in ALLOWED_MODEL_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model identifier '{requested}'. Allowed values: {list(ALLOWED_MODEL_IDS)}.",
        )
    return normalized


_LOADED_MODELS_IN_MEMORY: set[str] = set()


@lru_cache(maxsize=4)
def _load_model_cached(model_id: str, mtime: float) -> Any:
    artifact_path = MODELS_DIR / MODEL_REGISTRY[model_id]["artifact"]
    model = joblib.load(artifact_path)
    _LOADED_MODELS_IN_MEMORY.add(model_id)
    return model


def _load_model(model_id: str, registry: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown model identifier: '{model_id}'.")
    artifact_path = MODELS_DIR / MODEL_REGISTRY[model_id]["artifact"]
    if not artifact_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact for '{model_id}' is not available. Run `python -m src.run_pipeline` first.",
        )
    reg = registry if registry is not None else _load_json(MODELS_REGISTRY_PATH)
    model_meta = reg.get("models", {}).get(model_id, {})
    model = _load_model_cached(model_id, artifact_path.stat().st_mtime)
    return model, model_meta


def _resolve_and_load_model(requested: str | None) -> tuple[str, Any, dict[str, Any]]:
    """Resolve model ID and load cached artifact with a single registry lookup."""
    registry = _load_json(MODELS_REGISTRY_PATH)
    model_id = _resolve_model_id(requested, registry=registry)
    model, model_meta = _load_model(model_id, registry=registry)
    return model_id, model, model_meta


def _validate_and_split_batch_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate uploaded CSV rows and separate valid rows from invalid ones."""
    valid_indices: list[int] = []
    invalid_rows: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        row_errors: list[str] = []
        for col, (low, high) in DOMAIN_BOUNDS.items():
            val = pd.to_numeric(row.get(col), errors="coerce")
            if pd.isna(val):
                row_errors.append(f"{col} must be numeric")
            elif val < low or val > high:
                row_errors.append(f"{col}={val} outside [{low}, {high}]")

        intern_raw = str(row.get("Internship_Experience", "")).strip().lower()
        if intern_raw not in {"yes", "no"}:
            row_errors.append("Internship_Experience must be 'Yes' or 'No'")

        if row_errors:
            invalid_rows.append({"row_number": int(idx) + 2, "errors": row_errors})
        else:
            valid_indices.append(idx)

    valid_df = df.loc[valid_indices].copy().reset_index(drop=True)
    return valid_df, invalid_rows


def _read_uploaded_csv(file: UploadFile, content: bytes) -> pd.DataFrame:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded CSV exceeds the 2 MB size limit.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Failed to parse CSV file. Verify formatting.") from exc
    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file contains headers only and no data rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=400, detail=f"CSV exceeds maximum allowed row count ({MAX_BATCH_ROWS}).")
    return df


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found at web/index.html")
    return FileResponse(index_path)


@app.get("/health")
def health_check(response: Response) -> dict[str, Any]:
    available = {
        mid: (MODELS_DIR / info["artifact"]).exists()
        for mid, info in MODEL_REGISTRY.items()
    }
    any_ready = any(available.values())
    all_ready = all(available.values())
    if not any_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if any_ready else "degraded",
        "model_ready": str(any_ready).lower(),
        "all_models_ready": all_ready,
        "available_models": [mid for mid, ok in available.items() if ok],
        "loaded_models": sorted(_LOADED_MODELS_IN_MEMORY),
        "all_models_loaded": all(mid in _LOADED_MODELS_IN_MEMORY for mid in MODEL_REGISTRY),
        "model_version": MODEL_VERSION,
        "dataset_type": "synthetic",
        "supported_modes": ["fastapi"],
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    registry = _load_json(MODELS_REGISTRY_PATH)
    models_out = []
    for mid, info in MODEL_REGISTRY.items():
        available = (MODELS_DIR / info["artifact"]).exists()
        reg_entry = registry.get("models", {}).get(mid, {})
        models_out.append(
            {
                "model_id": mid,
                "display_name": info["display_name"],
                "short_label": info["short_label"],
                "available": available,
                "model_version": reg_entry.get("model_version", MODEL_VERSION),
                "calibration_method": reg_entry.get("calibration_method", "unknown"),
                "is_default_best": mid == registry.get("best_model_id"),
                "cv_5fold": reg_entry.get("cv_5fold", {}),
                "test_metrics": reg_entry.get("test_metrics", {}),
            }
        )
    return {
        "model_version": MODEL_VERSION,
        "best_model_id": registry.get("best_model_id", "random_forest"),
        "models": models_out,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    metadata = _load_json(MODEL_METADATA_PATH)
    if not metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found. Run the training pipeline first.")
    return metadata


@app.get("/dashboard-data")
def dashboard_data() -> dict[str, Any]:
    comparison = _load_json(REPORTS_DIR / "model_evaluation.json") or _load_json(METRICS_DIR / "model_comparison.json")
    eda = _load_json(METRICS_DIR / "eda_summary.json")
    quality = _load_json(METRICS_DIR / "data_quality_report.json")
    ablation = _load_json(REPORTS_DIR / "iq_ablation.json")
    shap_summary = _load_json(REPORTS_DIR / "shap_summary.json")
    drift = _load_json(REPORTS_DIR / "drift_report.json")
    if not comparison:
        raise HTTPException(status_code=404, detail="Metrics not found. Run `python -m src.run_pipeline` first.")

    figures = [p.name for p in sorted(FIGURES_DIR.glob("*.png"))] if FIGURES_DIR.exists() else []
    return {
        "comparison": comparison,
        "eda": eda,
        "quality": quality,
        "iq_ablation": ablation,
        "shap_summary": shap_summary,
        "drift_report": drift,
        "figures": figures,
        "synthetic_data_notice": SYNTHETIC_NOTICE,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_placement(student: StudentProfile) -> PredictionResponse:
    model_id, model, model_meta = _resolve_and_load_model(student.model)

    payload = student.model_dump(exclude={"model"})
    input_df = pd.DataFrame([payload])
    features = engineer_features(input_df, feature_cols=ENGINEERED_FEATURE_COLS)

    proba_placed = float(model.predict_proba(features)[0, 1])
    is_placed = proba_placed >= 0.5
    prediction = "Placed" if is_placed else "Not Placed"
    class_proba = proba_placed if is_placed else (1.0 - proba_placed)

    return PredictionResponse(
        prediction=prediction,
        probability=round(class_proba * 100.0, 2),
        placement_probability_pct=round(proba_placed * 100.0, 2),
        model=model_id,
        model_id=model_id,
        model_used=MODEL_REGISTRY[model_id]["display_name"],
        model_version=model_meta.get("model_version", MODEL_VERSION),
        calibration_method=model_meta.get("calibration_method", "unknown"),
        calibration_status=model_meta.get("calibration_status", "calibrated"),
        execution_mode="fastapi",
        dataset_type=model_meta.get("dataset_type", "synthetic"),
        synthetic_data_notice=SYNTHETIC_NOTICE,
    )


@app.post("/explain")
def explain_prediction(student: StudentProfile) -> dict[str, Any]:
    model_id, model, _ = _resolve_and_load_model(student.model)
    payload = student.model_dump(exclude={"model"})
    features = engineer_features(pd.DataFrame([payload]), feature_cols=ENGINEERED_FEATURE_COLS)
    try:
        explain_fn = _get_explain_fn()
        return explain_fn(model, model_id, features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not compute feature contributions.") from exc


@app.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
) -> dict[str, Any]:
    model_id, fitted_model, model_meta = _resolve_and_load_model(model)

    content = await file.read()
    raw_df = _read_uploaded_csv(file, content)

    missing_cols = [c for c in BASE_INPUT_COLS if c not in raw_df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required column(s): {', '.join(missing_cols)}",
        )

    valid_df, invalid_rows = _validate_and_split_batch_rows(raw_df)
    if valid_df.empty:
        return {
            "status": "no_valid_rows",
            "model_id": model_id,
            "model_used": MODEL_REGISTRY[model_id]["display_name"],
            "model_version": model_meta.get("model_version", MODEL_VERSION),
            "total_submitted": int(len(raw_df)),
            "processed_count": 0,
            "invalid_count": int(len(invalid_rows)),
            "invalid_rows": invalid_rows[:25],
            "class_counts": {"Placed": 0, "Not Placed": 0},
            "predictions": [],
            "csv_content": "",
            "synthetic_data_notice": SYNTHETIC_NOTICE,
        }

    # Normalize Internship_Experience casing before shared feature engineering.
    valid_df["Internship_Experience"] = valid_df["Internship_Experience"].astype("string").str.strip().str.title()
    features = engineer_features(valid_df[BASE_INPUT_COLS], feature_cols=ENGINEERED_FEATURE_COLS)
    probas = fitted_model.predict_proba(features)[:, 1]
    preds = ["Placed" if p >= 0.5 else "Not Placed" for p in probas]

    out_df = valid_df[BASE_INPUT_COLS].copy()
    out_df["Prediction"] = preds
    out_df["Placement_Probability_Pct"] = (probas * 100.0).round(2)
    out_df["Model_Used"] = MODEL_REGISTRY[model_id]["display_name"]

    placed_count = sum(1 for p in preds if p == "Placed")
    not_placed_count = len(preds) - placed_count

    return {
        "status": "completed",
        "model_id": model_id,
        "model_used": MODEL_REGISTRY[model_id]["display_name"],
        "model_version": model_meta.get("model_version", MODEL_VERSION),
        "calibration_method": model_meta.get("calibration_method", "unknown"),
        "total_submitted": int(len(raw_df)),
        "processed_count": int(len(valid_df)),
        "invalid_count": int(len(invalid_rows)),
        "invalid_rows": invalid_rows[:25],
        "class_counts": {"Placed": placed_count, "Not Placed": not_placed_count},
        "predictions": out_df.head(50).to_dict(orient="records"),
        "csv_content": out_df.to_csv(index=False),
        "synthetic_data_notice": SYNTHETIC_NOTICE,
    }


@app.post("/monitor/drift")
async def monitor_drift(file: UploadFile = File(...)) -> dict[str, Any]:
    if not CLEANED_DATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Reference dataset not found. Run training pipeline first.")
    content = await file.read()
    comparison_df = _read_uploaded_csv(file, content)

    ref_full = pd.read_csv(CLEANED_DATA_PATH)
    from sklearn.model_selection import train_test_split
    y = (ref_full[TARGET_COL].astype("string").str.strip().str.lower() == "yes").astype(int)
    ref_train, _ = train_test_split(ref_full, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    return compare_distributions(ref_train, comparison_df, label=f"uploaded_csv_vs_training_ref ({file.filename})")
