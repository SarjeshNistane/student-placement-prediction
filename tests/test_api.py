"""API tests covering health, models list, routing, SHAP explain, batch CSV, and drift."""

import io

from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

VALID_STUDENT = {
    "IQ": 115,
    "Prev_Sem_Result": 8.2,
    "CGPA": 8.6,
    "Academic_Performance": 8,
    "Internship_Experience": "Yes",
    "Extra_Curricular_Score": 7,
    "Communication_Skills": 8,
    "Projects_Completed": 3,
}


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_ready"] == "true"
    assert body["all_models_ready"] is True
    assert set(body["available_models"]) == {"logistic_regression", "decision_tree", "random_forest"}
    assert isinstance(body["model_version"], str) and body["model_version"]
    assert body["dataset_type"] == "synthetic"
    assert body["supported_modes"] == ["fastapi"]


def test_models_endpoint():
    res = client.get("/models")
    assert res.status_code == 200
    body = res.json()
    ids = {m["model_id"] for m in body["models"]}
    assert ids == {"logistic_regression", "decision_tree", "random_forest"}
    assert all(m["available"] for m in body["models"])


def test_predict_routes_to_each_requested_model():
    expected_names = {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
    }
    for model_id in ("logistic_regression", "decision_tree", "random_forest"):
        payload = {**VALID_STUDENT, "model": model_id}
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["prediction"] in {"Placed", "Not Placed"}
        assert 0.0 <= body["probability"] <= 100.0
        assert 0.0 <= body["placement_probability_pct"] <= 100.0
        assert body["model"] == model_id
        assert body["model_id"] == model_id
        assert body["model_used"] == expected_names[model_id]
        assert isinstance(body["model_version"], str) and body["model_version"]
        assert isinstance(body["calibration_method"], str) and body["calibration_method"]
        assert body["calibration_status"] == "calibrated"
        assert body["execution_mode"] == "fastapi"
        assert body["dataset_type"] == "synthetic"
        assert "synthetic" in body["synthetic_data_notice"].lower()


def test_predict_rejects_unknown_model_id():
    res = client.post("/predict", json={**VALID_STUDENT, "model": "xgboost_fake"})
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "Unsupported model" in detail
    assert "Traceback" not in res.text


def test_predict_missing_artifact_returns_503(monkeypatch, tmp_path):
    from api import app as app_module

    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path)
    res = client.post("/predict", json={**VALID_STUDENT, "model": "random_forest"})
    assert res.status_code == 503
    detail = res.json()["detail"]
    assert "not available" in detail.lower()
    assert "Traceback" not in res.text


def test_predict_rejects_invalid_numeric_input():
    res = client.post("/predict", json={**VALID_STUDENT, "CGPA": 15.0})
    assert res.status_code == 422
    assert "Traceback" not in res.text


def test_explain_error_does_not_expose_traceback(monkeypatch):
    from api import app as app_module

    def _boom(*args, **kwargs):
        raise RuntimeError("secret internal failure")

    monkeypatch.setattr(app_module, "explain_single_prediction", _boom)
    res = client.post("/explain", json={**VALID_STUDENT, "model": "random_forest"})
    assert res.status_code == 500
    assert res.json()["detail"] == "Could not compute feature contributions."
    assert "secret internal failure" not in res.text
    assert "Traceback" not in res.text


def test_explain_endpoint_returns_contributions():
    res = client.post("/explain", json={**VALID_STUDENT, "model": "random_forest"})
    assert res.status_code == 200
    body = res.json()
    assert body["model_id"] == "random_forest"
    assert len(body["top_contributions"]) > 0


def test_batch_predict_valid_and_invalid_rows():
    csv_text = (
        "IQ,Prev_Sem_Result,CGPA,Academic_Performance,Internship_Experience,Extra_Curricular_Score,Communication_Skills,Projects_Completed\n"
        "118,8.4,8.8,8,Yes,7,9,4\n"
        "90,5.5,5.8,4,No,2,3,0\n"
        "999,5.5,5.8,4,No,2,3,0\n"
    )
    res = client.post(
        "/predict/batch",
        files={"file": ("students.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
        data={"model": "random_forest"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_submitted"] == 3
    assert body["processed_count"] == 2
    assert body["invalid_count"] == 1
    assert body["model_id"] == "random_forest"
    assert "Prediction" in body["csv_content"]


def test_batch_predict_rejects_empty_and_missing_columns():
    res_empty = client.post(
        "/predict/batch",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert res_empty.status_code == 400

    res_missing = client.post(
        "/predict/batch",
        files={"file": ("bad.csv", io.BytesIO(b"IQ,CGPA\n110,8.0\n"), "text/csv")},
    )
    assert res_missing.status_code == 400
    assert "missing required column" in res_missing.json()["detail"].lower()


def test_monitor_drift_endpoint():
    csv_text = (
        "IQ,Prev_Sem_Result,CGPA,Academic_Performance,Internship_Experience,Extra_Curricular_Score,Communication_Skills,Projects_Completed\n"
        "118,8.4,8.8,8,Yes,7,9,4\n"
        "95,6.2,6.5,5,No,3,5,1\n"
        "105,7.4,7.6,6,Yes,5,6,2\n"
    )
    res = client.post(
        "/monitor/drift",
        files={"file": ("new_cohort.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert "numeric_drift" in body
    assert "CGPA" in body["numeric_drift"]
    assert "psi" in body["numeric_drift"]["CGPA"]
