"""Shared domain-driven feature engineering used identically by training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DOMAIN_BOUNDS, ID_COL, MISSING_PLACEHOLDERS, REQUIRED_INPUT_COLS, TARGET_COL

BASE_INPUT_COLS = list(REQUIRED_INPUT_COLS)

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

# Reduced feature set for the IQ ablation experiment.
ENGINEERED_FEATURE_COLS_NO_IQ = [col for col in ENGINEERED_FEATURE_COLS if col != "IQ"]


def _encode_internship_binary(series: pd.Series) -> pd.Series:
    """Map Yes/No strings to 1.0/0.0 while preserving missing values as NaN."""
    nullable = series.astype("string").str.strip()
    lower = nullable.str.lower()
    is_missing = nullable.isna() | lower.isin(MISSING_PLACEHOLDERS)
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[(~is_missing) & (lower == "yes")] = 1.0
    out.loc[(~is_missing) & (lower == "no")] = 0.0
    return out


def validate_input_rows(df: pd.DataFrame) -> list[str]:
    """Validate raw student input rows and return human-readable error messages (if any)."""
    errors: list[str] = []
    missing_cols = [c for c in BASE_INPUT_COLS if c not in df.columns]
    if missing_cols:
        return [f"Missing required column(s): {', '.join(missing_cols)}"]

    for col, (low, high) in DOMAIN_BOUNDS.items():
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad_type = int((df[col].notna() & numeric.isna()).sum())
        if bad_type > 0:
            errors.append(f"Column '{col}' has {bad_type} non-numeric value(s).")
        out_of_range = int(((numeric < low) | (numeric > high)).sum())
        if out_of_range > 0:
            errors.append(f"Column '{col}' has {out_of_range} value(s) outside [{low}, {high}].")

    intern_norm = df["Internship_Experience"].astype("string").str.strip().str.lower()
    invalid_intern = int(
        (intern_norm.notna() & (~intern_norm.isin({"yes", "no"} | MISSING_PLACEHOLDERS))).sum()
    )
    if invalid_intern > 0:
        errors.append(
            f"Column 'Internship_Experience' has {invalid_intern} invalid value(s); expected 'Yes' or 'No'."
        )
    return errors


def engineer_features(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Transform raw student attributes into strictly ordered, model-ready features.

    - Excludes high-cardinality identifier `College_ID` if present.
    - Preserves missing values as NaN so downstream sklearn SimpleImputer learns
      imputation statistics strictly from training folds (preventing data leakage).
    """
    cols = feature_cols or ENGINEERED_FEATURE_COLS
    out = df.copy()

    # Coerce numeric columns cleanly without masking NaN.
    for col in DOMAIN_BOUNDS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["Internship_Binary"] = _encode_internship_binary(out["Internship_Experience"])

    # Domain-meaningful derived features (NaN propagates naturally if inputs are missing).
    out["Academic_Momentum"] = out["CGPA"] - out["Prev_Sem_Result"]
    out["Avg_Academic_Score"] = (out["CGPA"] + out["Prev_Sem_Result"]) / 2.0
    out["Skill_Index"] = (out["Communication_Skills"] + out["Extra_Curricular_Score"]) / 2.0
    out["Practical_Exposure"] = out["Projects_Completed"] + (2.0 * out["Internship_Binary"])
    out["CGPA_x_Comm"] = out["CGPA"] * out["Communication_Skills"]

    return out[cols].copy()


def prepare_training_data(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned DataFrame into engineered feature matrix X and binary target y."""
    cols_to_drop = [c for c in (ID_COL,) if c in df.columns]
    working = df.drop(columns=cols_to_drop)
    X = engineer_features(working, feature_cols=feature_cols)

    target_norm = working[TARGET_COL].astype("string").str.strip().str.lower()
    if not set(target_norm.dropna().unique()).issubset({"yes", "no"}):
        raise ValueError(f"Unexpected values in target '{TARGET_COL}': {target_norm.unique().tolist()}")
    y = (target_norm == "yes").astype(int)
    return X, y
