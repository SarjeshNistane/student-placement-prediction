"""Integration test verifying raw -> clean -> engineer -> reload model -> predict."""

import joblib
import pandas as pd

from src.config import MODEL_PATH, RAW_DATA_PATH
from src.data_cleaning import clean_and_validate, load_raw_data
from src.feature_engineering import BASE_INPUT_COLS, engineer_features


def test_end_to_end_pipeline_inference_consistency():
    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df, report = clean_and_validate(raw_df, save_outputs=False)
    assert report["cleaned_shape"][0] > 0
    assert sum(report["missing_values_after"].values()) == 0

    sample = cleaned_df[BASE_INPUT_COLS].head(10).copy()
    feats = engineer_features(sample)
    model = joblib.load(MODEL_PATH)
    probas = model.predict_proba(feats)[:, 1]
    assert len(probas) == 10
    assert all(0.0 <= float(p) <= 1.0 for p in probas)
