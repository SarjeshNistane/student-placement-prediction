"""Step 2: Data cleaning, validation, and outlier assessment."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    METRICS_DIR,
    NUMERIC_COLS,
    RAW_DATA_PATH,
    TARGET_COL,
    ensure_directories,
)

# Valid domain bounds for each numeric column (used for validation checks).
DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "IQ": (40, 160),
    "Prev_Sem_Result": (0.0, 10.0),
    "CGPA": (0.0, 10.0),
    "Academic_Performance": (0, 10),
    "Extra_Curricular_Score": (0, 10),
    "Communication_Skills": (0, 10),
    "Projects_Completed": (0, 20),
}


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw placement dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    return pd.read_csv(path)


def clean_and_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run data validation, handle missing/duplicate/inconsistent records, and flag outliers."""
    ensure_directories()
    report: dict[str, Any] = {
        "raw_shape": list(df.shape),
        "raw_columns": list(df.columns),
        "missing_values_before": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows_before": int(df.duplicated().sum()),
        "range_violations_fixed": {},
        "iqr_outliers_summary": {},
        "inconsistent_labels_fixed": 0,
    }

    cleaned = df.copy()

    # 1. Strip whitespace in string columns and standardize categorical labels.
    str_cols = cleaned.select_dtypes(include="object").columns
    for col in str_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in ("Internship_Experience", TARGET_COL):
        before = cleaned[col].copy()
        cleaned[col] = cleaned[col].str.title()
        report["inconsistent_labels_fixed"] += int((before != cleaned[col]).sum())

    # 2. Remove exact duplicate rows.
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 3. Impute any missing values safely (median for numeric, mode for categorical).
    for col in NUMERIC_COLS:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    for col in ("Internship_Experience", TARGET_COL):
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    # 4. Enforce domain bounds (e.g., CGPA clipped to [0, 10] if slight synthetic overshoot exists).
    for col, (low, high) in DOMAIN_BOUNDS.items():
        out_of_range = ((cleaned[col] < low) | (cleaned[col] > high)).sum()
        if out_of_range > 0:
            report["range_violations_fixed"][col] = {
                "count": int(out_of_range),
                "min_before": float(cleaned[col].min()),
                "max_before": float(cleaned[col].max()),
                "clipped_to": [low, high],
            }
            cleaned[col] = cleaned[col].clip(lower=low, upper=high)

    # 5. Detect IQR outliers (report & keep valid human variance; do not blindly drop).
    for col in NUMERIC_COLS:
        q1 = float(cleaned[col].quantile(0.25))
        q3 = float(cleaned[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
        report["iqr_outliers_summary"][col] = {
            "count": outlier_count,
            "pct": round(100.0 * outlier_count / len(cleaned), 2),
            "iqr_bounds": [round(lower, 2), round(upper, 2)],
            "action": "retained (plausible student variance)",
        }

    # 6. Validate expected target labels.
    valid_target = set(cleaned[TARGET_COL].unique())
    if not valid_target.issubset({"Yes", "No"}):
        raise ValueError(f"Unexpected target values found: {valid_target}")

    report["cleaned_shape"] = list(cleaned.shape)
    report["missing_values_after"] = {k: int(v) for k, v in cleaned.isna().sum().items()}
    report["duplicate_rows_after"] = int(cleaned.duplicated().sum())
    report["target_distribution"] = {
        k: int(v) for k, v in cleaned[TARGET_COL].value_counts().items()
    }
    report["target_positive_rate_pct"] = round(
        100.0 * (cleaned[TARGET_COL] == "Yes").mean(), 2
    )

    cleaned.to_csv(CLEANED_DATA_PATH, index=False)
    report_path = METRICS_DIR / "data_quality_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return cleaned, report


if __name__ == "__main__":
    raw_df = load_raw_data()
    _, quality_report = clean_and_validate(raw_df)
    print(json.dumps(quality_report, indent=2))
