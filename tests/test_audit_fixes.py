"""Audit verification tests for separation, calibration, nested CV, and claims."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app

ROOT = Path(__file__).resolve().parent.parent
NESTED_CV_PATH = ROOT / "reports" / "nested_cv_results.json"
CALIBRATION_PATH = ROOT / "reports" / "calibration_results.json"
WEB_HTML_PATH = ROOT / "web" / "index.html"
DOCS_HTML_PATH = ROOT / "docs" / "index.html"

EXPECTED_MODELS = ("logistic_regression", "decision_tree", "random_forest")
FOLD_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")

VALID_PROFILE = {
    "IQ": 115,
    "Prev_Sem_Result": 8.0,
    "CGPA": 8.4,
    "Academic_Performance": 8,
    "Internship_Experience": "Yes",
    "Extra_Curricular_Score": 7,
    "Communication_Skills": 8,
    "Projects_Completed": 3,
}


def test_nested_cv_report_schema() -> None:
    assert NESTED_CV_PATH.exists(), "reports/nested_cv_results.json is missing"
    data = json.loads(NESTED_CV_PATH.read_text(encoding="utf-8"))

    assert data.get("dataset_type") == "synthetic"
    assert data.get("outer_folds") == 5
    assert data.get("inner_folds") == 3
    assert isinstance(data.get("synthetic_data_notice"), str) and data["synthetic_data_notice"]

    models = data.get("models", {})
    for model_id in EXPECTED_MODELS:
        assert model_id in models, f"Missing {model_id} in nested CV report"
        entry = models[model_id]
        folds = entry.get("folds", [])
        assert len(folds) == 5, f"{model_id} should have 5 outer folds"
        for idx, fold in enumerate(folds, start=1):
            assert fold.get("fold") == idx
            assert isinstance(fold.get("best_params"), dict)
            for metric in FOLD_METRICS:
                val = fold.get(metric)
                assert isinstance(val, (int, float))
                assert 0.0 <= val <= 1.0, f"{model_id} fold {idx} {metric} out of range: {val}"

        summary = entry.get("summary", {})
        for metric in FOLD_METRICS:
            mean = summary.get(f"{metric}_mean")
            std = summary.get(f"{metric}_std")
            assert isinstance(mean, (int, float)) and 0.0 <= mean <= 1.0
            assert isinstance(std, (int, float)) and 0.0 <= std <= 1.0


def test_calibration_report_schema() -> None:
    assert CALIBRATION_PATH.exists(), "reports/calibration_results.json is missing"
    data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))

    assert data.get("dataset_type") == "synthetic"
    assert data.get("calibration_status") == "calibrated"
    assert isinstance(data.get("synthetic_data_notice"), str) and data["synthetic_data_notice"]

    models = data.get("models", {})
    for model_id in EXPECTED_MODELS:
        assert model_id in models, f"Missing {model_id} in calibration report"
        entry = models[model_id]
        assert entry.get("calibration_status") == "calibrated"
        assert entry.get("selected_method") in {"uncalibrated", "sigmoid", "isotonic"}

        cv_brier = entry.get("cv_brier_scores", {})
        for method in ("uncalibrated", "sigmoid", "isotonic"):
            val = cv_brier.get(method)
            assert isinstance(val, (int, float)) and 0.0 <= val <= 1.0

        assert isinstance(entry.get("test_brier_raw"), (int, float))
        assert isinstance(entry.get("test_brier_calibrated"), (int, float))


@pytest.mark.parametrize("html_path", [WEB_HTML_PATH, DOCS_HTML_PATH])
def test_no_misleading_labels_or_claims(html_path: Path) -> None:
    text = html_path.read_text(encoding="utf-8")

    # Strip JS single-quoted internal preset key 'borderline' before case-insensitive check
    visible_text = re.sub(r"applyPreset\('borderline'\)", "", text)
    visible_text = re.sub(r"^\s*borderline\s*:", "", visible_text, flags=re.MULTILINE)

    forbidden = [
        "At-Risk",
        "Borderline",
        "High Performer",
        "Most accurate and reliable",
        "identify at-risk students early",
    ]
    for phrase in forbidden:
        assert phrase.lower() not in visible_text.lower(), (
            f"Found forbidden phrase '{phrase}' in {html_path.name}"
        )


@pytest.mark.parametrize("html_path", [WEB_HTML_PATH, DOCS_HTML_PATH])
def test_separation_and_probability_terminology(html_path: Path) -> None:
    text = html_path.read_text(encoding="utf-8")

    assert "let compareModelName" in text
    assert "let inferenceModelId" in text
    assert "Model estimate" in text
    assert "Calibrated model probability" in text
    assert "Synthetic Demo Data" in text

    # Ensure selectModel() (Section B comparison) does not mutate inferenceModelId or call runPrediction()
    match = re.search(r"function selectModel\(modelName\)\s*\{(.*?)\n    \}", text, flags=re.DOTALL)
    assert match is not None, f"selectModel() not found in {html_path.name}"
    body = match.group(1)
    assert "inferenceModelId" not in body, f"selectModel() must not mutate inferenceModelId in {html_path.name}"
    assert "runPrediction(" not in body, f"selectModel() must not call runPrediction() in {html_path.name}"


def test_docs_no_silent_random_forest_fallback() -> None:
    text = DOCS_HTML_PATH.read_text(encoding="utf-8")

    # Regardless of mode, Random Forest must never silently fall back to browser inference.
    assert "Requires FastAPI backend" in text
    assert "No browser fallback was applied" in text
    assert "function predictWithRandomForest" not in text

    # In static-only mode (empty API_BASE_URL), the RF button must be disabled.
    # In live-API mode (non-empty API_BASE_URL), RF is allowed only via FastAPI backend.
    if re.search(r'const API_BASE_URL\s*=\s*"";', text):
        assert 'data-pred-model="random_forest" disabled' in text
    else:
        assert re.search(r'const API_BASE_URL\s*=\s*"https://[^"]+";', text)
        assert 'if (modelId === "random_forest" && !API_BASE_URL)' in text


def test_api_identity_calibration_and_execution_mode() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h = health.json()
        assert h.get("dataset_type") == "synthetic"
        assert h.get("supported_modes") == ["fastapi"]

        for model_id in EXPECTED_MODELS:
            res = client.post("/predict", json={**VALID_PROFILE, "model": model_id})
            assert res.status_code == 200, f"/predict failed for {model_id}: {res.text}"
            body = res.json()
            assert body.get("model") == model_id
            assert body.get("model_id") == model_id
            assert isinstance(body.get("model_used"), str) and body["model_used"]
            assert isinstance(body.get("model_version"), str) and body["model_version"]
            assert body.get("calibration_status") == "calibrated"
            assert body.get("execution_mode") == "fastapi"
            assert body.get("dataset_type") == "synthetic"
            assert isinstance(body.get("synthetic_data_notice"), str) and body["synthetic_data_notice"]
