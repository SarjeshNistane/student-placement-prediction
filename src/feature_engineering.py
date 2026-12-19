"""Step 4: Domain-driven feature engineering shared by training and inference."""

from __future__ import annotations

import pandas as pd

from src.config import ID_COL, TARGET_COL

BASE_INPUT_COLS = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Internship_Experience",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
]

ENGINEERED_FEATURE_COLS = [
    "IQ",
    "Prev_Sem_Result",
    "CGPA",
    "Academic_Performance",
    "Internship_Binary",
    "Extra_Curricular_Score",
    "Communication_Skills",
    "Projects_Completed",
    "Academic_Momentum",
    "Avg_Academic_Score",
    "Skill_Index",
    "Practical_Exposure",
    "CGPA_x_Comm",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw student attributes into model-ready features.

    Drops high-cardinality identifier `College_ID` (if present) and constructs
    domain-meaningful academic, soft-skill, and practical-readiness features.
    """
    out = df.copy()

    # Encode binary categorical column deterministically.
    intern_series = out["Internship_Experience"].astype(str).str.strip().str.title()
    out["Internship_Binary"] = (intern_series == "Yes").astype(int)

    # Academic progression & composite standing.
    out["Academic_Momentum"] = out["CGPA"] - out["Prev_Sem_Result"]
    out["Avg_Academic_Score"] = (out["CGPA"] + out["Prev_Sem_Result"]) / 2.0

    # Composite soft skills and hands-on readiness.
    out["Skill_Index"] = (out["Communication_Skills"] + out["Extra_Curricular_Score"]) / 2.0
    out["Practical_Exposure"] = out["Projects_Completed"] + (2 * out["Internship_Binary"])

    # Interaction term between core academic score and communication skills.
    out["CGPA_x_Comm"] = out["CGPA"] * out["Communication_Skills"]

    # Return strictly ordered modeling columns (excluding ID and target).
    return out[ENGINEERED_FEATURE_COLS]


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned DataFrame into engineered feature matrix X and binary target y."""
    cols_to_drop = [c for c in (ID_COL,) if c in df.columns]
    working = df.drop(columns=cols_to_drop)
    X = engineer_features(working)
    y = (working[TARGET_COL].astype(str).str.strip().str.title() == "Yes").astype(int)
    return X, y
