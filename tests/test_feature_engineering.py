"""Unit tests for src/feature_engineering.py."""

import numpy as np
import pandas as pd

from src.feature_engineering import (
    ENGINEERED_FEATURE_COLS,
    ENGINEERED_FEATURE_COLS_NO_IQ,
    engineer_features,
    prepare_training_data,
    validate_input_rows,
)


def _single_student() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "IQ": 115,
                "Prev_Sem_Result": 8.0,
                "CGPA": 8.6,
                "Academic_Performance": 8,
                "Internship_Experience": "Yes",
                "Extra_Curricular_Score": 6,
                "Communication_Skills": 8,
                "Projects_Completed": 3,
            }
        ]
    )


def test_derived_features_and_strict_column_order():
    df = _single_student()
    feats = engineer_features(df)
    assert list(feats.columns) == ENGINEERED_FEATURE_COLS
    row = feats.iloc[0]
    assert row["Internship_Binary"] == 1.0
    assert np.isclose(row["Academic_Momentum"], 0.6)
    assert np.isclose(row["Avg_Academic_Score"], 8.3)
    assert np.isclose(row["Skill_Index"], 7.0)
    assert np.isclose(row["Practical_Exposure"], 5.0)
    assert np.isclose(row["CGPA_x_Comm"], 8.6 * 8.0)


def test_training_and_inference_features_match_identically():
    inf_df = _single_student()
    train_df = inf_df.copy()
    train_df["College_ID"] = "CLG999"
    train_df["Placement"] = "Yes"

    X_train_row, y_train_row = prepare_training_data(train_df)
    X_inf_row = engineer_features(inf_df)

    pd.testing.assert_frame_equal(X_train_row, X_inf_row)
    assert int(y_train_row.iloc[0]) == 1


def test_missing_internship_preserved_as_nan_for_imputer():
    df = _single_student()
    df.loc[0, "Internship_Experience"] = np.nan
    feats = engineer_features(df)
    assert np.isnan(feats.loc[0, "Internship_Binary"])
    assert np.isnan(feats.loc[0, "Practical_Exposure"])


def test_no_iq_feature_set_excludes_iq():
    assert "IQ" not in ENGINEERED_FEATURE_COLS_NO_IQ
    feats = engineer_features(_single_student(), feature_cols=ENGINEERED_FEATURE_COLS_NO_IQ)
    assert "IQ" not in feats.columns
    assert len(feats.columns) == len(ENGINEERED_FEATURE_COLS) - 1


def test_validate_input_rows_catches_bad_values():
    df = _single_student()
    df.loc[0, "CGPA"] = 12.0
    df.loc[0, "Internship_Experience"] = "Maybe"
    errors = validate_input_rows(df)
    assert any("CGPA" in e for e in errors)
    assert any("Internship_Experience" in e for e in errors)
