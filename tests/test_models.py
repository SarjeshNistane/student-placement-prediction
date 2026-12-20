"""Model artifact, serialization, probability-range, and browser-export tests."""

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BROWSER_MODELS_PATH,
    MODELS_DIR,
    MODELS_REGISTRY_PATH,
    MODEL_PATH,
    MODEL_REGISTRY,
)
from src.feature_engineering import ENGINEERED_FEATURE_COLS, engineer_features


def _sample_profiles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "IQ": 120, "Prev_Sem_Result": 8.4, "CGPA": 8.9, "Academic_Performance": 8,
                "Internship_Experience": "Yes", "Extra_Curricular_Score": 8,
                "Communication_Skills": 9, "Projects_Completed": 4,
            },
            {
                "IQ": 88, "Prev_Sem_Result": 5.8, "CGPA": 5.9, "Academic_Performance": 4,
                "Internship_Experience": "No", "Extra_Curricular_Score": 3,
                "Communication_Skills": 3, "Projects_Completed": 0,
            },
        ]
    )


def test_all_registered_models_load_and_predict_valid_probabilities():
    assert MODELS_REGISTRY_PATH.exists()
    feats = engineer_features(_sample_profiles())
    for model_id, info in MODEL_REGISTRY.items():
        path = MODELS_DIR / info["artifact"]
        assert path.exists(), f"Missing artifact for {model_id}: {path}"
        model = joblib.load(path)
        probas = model.predict_proba(feats)
        assert probas.shape == (2, 2)
        assert np.all((probas >= 0.0) & (probas <= 1.0))
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-6)


def test_serialization_roundtrip_consistency():
    model = joblib.load(MODEL_PATH)
    feats = engineer_features(_sample_profiles())
    p1 = model.predict_proba(feats)
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td) / "model.joblib"
        joblib.dump(model, tmp_path)
        reloaded = joblib.load(tmp_path)
        p2 = reloaded.predict_proba(feats)
    assert np.allclose(p1, p2, atol=1e-12)


def test_browser_export_contains_expected_schema():
    assert BROWSER_MODELS_PATH.exists()
    bundle = json.loads(BROWSER_MODELS_PATH.read_text(encoding="utf-8"))
    assert bundle["features"] == ENGINEERED_FEATURE_COLS
    assert "logistic_regression" in bundle["models"]
    assert "decision_tree" in bundle["models"]
    assert "random_forest" in bundle["backend_only_models"]
    lr = bundle["models"]["logistic_regression"]
    assert len(lr["coef"]) == len(ENGINEERED_FEATURE_COLS)
    assert len(lr["scaler_mean"]) == len(ENGINEERED_FEATURE_COLS)
    assert len(lr["scaler_scale"]) == len(ENGINEERED_FEATURE_COLS)
