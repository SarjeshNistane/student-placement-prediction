"""Unit tests for src/data_cleaning.py."""

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_and_validate


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "College_ID": ["CLG001", "CLG002", "CLG003", "CLG004"],
            "IQ": [110, 95, 125, 100],
            "Prev_Sem_Result": [8.1, 6.5, 9.0, 7.2],
            "CGPA": [8.4, 6.8, 10.35, 7.5],
            "Academic_Performance": [8, 6, 9, 7],
            "Internship_Experience": [" yes ", "NO", "Yes", "No"],
            "Extra_Curricular_Score": [7, 4, 8, 5],
            "Communication_Skills": [8, 5, 9, 6],
            "Projects_Completed": [3, 1, 4, 2],
            "Placement": ["yes", " no", "Yes", "No"],
        }
    )


def test_cleans_whitespace_casing_and_clips_cgpa():
    df = _sample_df()
    cleaned, report = clean_and_validate(df, save_outputs=False)
    assert cleaned["Internship_Experience"].tolist() == ["Yes", "No", "Yes", "No"]
    assert cleaned["Placement"].tolist() == ["Yes", "No", "Yes", "No"]
    assert cleaned["CGPA"].max() == 10.0
    assert report["range_violations_fixed"]["CGPA"]["count"] == 1
    assert report["inconsistent_labels_fixed"] >= 2


def test_missing_values_and_placeholders_not_converted_to_literal_nan():
    df = _sample_df()
    df.loc[1, "Internship_Experience"] = np.nan
    df.loc[2, "Internship_Experience"] = "  N/A  "
    df.loc[0, "CGPA"] = np.nan
    cleaned, report = clean_and_validate(df, save_outputs=False)
    assert cleaned["Internship_Experience"].isna().sum() == 0
    assert not cleaned["Internship_Experience"].isin(["Nan", "nan", "N/A"]).any()
    assert report["missing_values_before"]["Internship_Experience"] == 2
    assert report["missing_values_before"]["CGPA"] == 1
    assert report["missing_values_after"]["CGPA"] == 0


def test_removes_exact_duplicates():
    df = _sample_df()
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    cleaned, report = clean_and_validate(df_dup, save_outputs=False)
    assert report["duplicate_rows_before"] == 1
    assert report["duplicate_rows_after"] == 0
    assert len(cleaned) == len(df)


def test_handles_invalid_numeric_and_unexpected_category():
    df = _sample_df()
    df["IQ"] = df["IQ"].astype(object)
    df.loc[0, "IQ"] = "abc"
    df.loc[1, "Internship_Experience"] = "Maybe"
    cleaned, report = clean_and_validate(df, save_outputs=False)
    assert report["invalid_numeric_values"]["IQ"] == 1
    assert report["unexpected_categories"]["Internship_Experience"]["count"] == 1
    assert cleaned["IQ"].isna().sum() == 0
    assert cleaned["Internship_Experience"].isin({"Yes", "No"}).all()


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        clean_and_validate(pd.DataFrame(), save_outputs=False)


def test_rejects_missing_required_columns():
    df = _sample_df().drop(columns=["CGPA"])
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_and_validate(df, save_outputs=False)


def test_unexpected_target_label_raises():
    df = _sample_df()
    df.loc[0, "Placement"] = "Pending"
    with pytest.raises(ValueError, match="Unexpected target values"):
        clean_and_validate(df, save_outputs=False)
