"""Data cleaning, validation, missing-value handling, and outlier profiling.

Follows a strict sequence so missing values are never converted to literal
strings like `"nan"` prior to imputation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    CLEANED_DATA_PATH,
    DOMAIN_BOUNDS,
    ID_COL,
    METRICS_DIR,
    MISSING_PLACEHOLDERS,
    NUMERIC_COLS,
    RAW_DATA_PATH,
    REQUIRED_INPUT_COLS,
    TARGET_COL,
    VALID_BINARY_LABELS,
    ensure_directories,
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw placement dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    df = pd.read_csv(path, keep_default_na=True)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    return df


def _normalize_string_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip whitespace and convert missing placeholders to pd.NA using nullable string dtype."""
    nullable = series.astype("string").str.strip()
    lower_mask = nullable.str.lower().isin(MISSING_PLACEHOLDERS)
    placeholder_count = int(lower_mask.fillna(False).sum())
    nullable = nullable.mask(lower_mask, pd.NA)
    return nullable, placeholder_count


def clean_and_validate(
    df: pd.DataFrame,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate schema, normalize categories, impute missing values safely, and profile outliers.

    Order of operations:
      1. Inspect schema, shape, dtypes, and reject empty / missing-column inputs.
      2. Normalize string columns using Pandas nullable string dtype and convert
         textual missing placeholders to pd.NA *before* missing-value counts/imputation.
      3. Coerce numeric columns safely and record invalid non-numeric entries.
      4. Count & remove exact duplicate rows.
      5. Validate categorical domains and impute missing values (median / mode).
      6. Validate and clip numerical domain-bound violations (documented in report).
      7. Profile IQR outliers (retained as plausible tail variance, never silently dropped).
      8. Validate final target labels and optionally persist cleaned CSV + JSON report.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty; cannot clean an empty dataset.")

    required_cols = set(REQUIRED_INPUT_COLS + [TARGET_COL])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if save_outputs:
        ensure_directories()

    cleaned = df.copy()
    operations: list[str] = []

    report: dict[str, Any] = {
        "raw_shape": [int(df.shape[0]), int(df.shape[1])],
        "raw_columns": list(df.columns),
        "dtypes_before": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_placeholders_converted": {},
        "invalid_numeric_values": {},
        "unexpected_categories": {},
        "inconsistent_labels_fixed": 0,
        "range_violations_fixed": {},
        "iqr_outliers_summary": {},
        "cleaning_operations": operations,
    }

    # 1. Normalize string/categorical columns safely using nullable string dtype.
    string_candidate_cols = [
        col for col in cleaned.columns
        if col in CATEGORICAL_COLS or col in (TARGET_COL, ID_COL)
        or cleaned[col].dtype == "object" or pd.api.types.is_string_dtype(cleaned[col])
    ]
    for col in string_candidate_cols:
        if col in NUMERIC_COLS:
            continue
        cleaned[col], placeholders = _normalize_string_series(cleaned[col])
        if placeholders > 0:
            report["missing_placeholders_converted"][col] = placeholders
            operations.append(f"Converted {placeholders} missing placeholder(s) to NA in '{col}'.")

    # 2. Standardize casing on known binary categorical columns without losing NA.
    for col in ("Internship_Experience", TARGET_COL):
        before = cleaned[col].copy()
        cleaned[col] = cleaned[col].str.title()
        # Count rows where non-null values changed casing.
        changed = int(((before.notna()) & (before != cleaned[col])).sum())
        if changed > 0:
            report["inconsistent_labels_fixed"] += changed
            operations.append(f"Standardized casing for {changed} value(s) in '{col}'.")

        invalid_mask = cleaned[col].notna() & (~cleaned[col].isin(VALID_BINARY_LABELS))
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            bad_vals = sorted(cleaned.loc[invalid_mask, col].dropna().unique().tolist())
            report["unexpected_categories"][col] = {"count": invalid_count, "values": bad_vals}
            if col == TARGET_COL:
                raise ValueError(f"Unexpected target values found in '{TARGET_COL}': {bad_vals}")
            cleaned.loc[invalid_mask, col] = pd.NA
            operations.append(
                f"Replaced {invalid_count} invalid category value(s) {bad_vals} in '{col}' with NA."
            )

    # 3. Coerce numeric columns cleanly, logging non-numeric entries as missing.
    for col in NUMERIC_COLS:
        if not pd.api.types.is_numeric_dtype(cleaned[col]):
            was_present = cleaned[col].notna()
            coerced = pd.to_numeric(cleaned[col], errors="coerce")
            newly_invalid = int((was_present & coerced.isna()).sum())
            if newly_invalid > 0:
                report["invalid_numeric_values"][col] = newly_invalid
                operations.append(f"Coerced {newly_invalid} non-numeric value(s) to NaN in '{col}'.")
            cleaned[col] = coerced

    # Record missing values AFTER placeholder normalization & invalid-value coercion,
    # and BEFORE imputation, so nothing is hidden as literal "nan".
    report["missing_values_before"] = {k: int(v) for k, v in cleaned.isna().sum().items()}
    report["duplicate_rows_before"] = int(cleaned.duplicated().sum())

    # 4. Drop exact duplicate rows.
    if report["duplicate_rows_before"] > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        operations.append(f"Removed {report['duplicate_rows_before']} exact duplicate row(s).")

    # 5. Drop rows with missing target label (never fabricate ground-truth labels).
    missing_target = int(cleaned[TARGET_COL].isna().sum())
    if missing_target > 0:
        cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        operations.append(f"Dropped {missing_target} row(s) with missing target '{TARGET_COL}'.")

    if cleaned.empty:
        raise ValueError("No valid rows remain after removing missing target labels.")

    # 6. Impute missing feature values (median for numeric, mode for categorical).
    for col in NUMERIC_COLS:
        na_count = int(cleaned[col].isna().sum())
        if na_count > 0:
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)
            operations.append(f"Imputed {na_count} missing value(s) in '{col}' with median ({median_val:.4f}).")

    for col in CATEGORICAL_COLS:
        na_count = int(cleaned[col].isna().sum())
        if na_count > 0:
            mode_series = cleaned[col].mode(dropna=True)
            mode_val = mode_series.iloc[0] if not mode_series.empty else "No"
            cleaned[col] = cleaned[col].fillna(mode_val)
            operations.append(f"Imputed {na_count} missing value(s) in '{col}' with mode ('{mode_val}').")

    # 7. Enforce domain bounds (e.g., CGPA clipped to [0, 10] when synthetic overshoot occurs).
    for col, (low, high) in DOMAIN_BOUNDS.items():
        out_of_range = int(((cleaned[col] < low) | (cleaned[col] > high)).sum())
        if out_of_range > 0:
            report["range_violations_fixed"][col] = {
                "count": out_of_range,
                "min_before": round(float(cleaned[col].min()), 4),
                "max_before": round(float(cleaned[col].max()), 4),
                "clipped_to": [low, high],
            }
            cleaned[col] = cleaned[col].clip(lower=low, upper=high)
            operations.append(f"Clipped {out_of_range} out-of-range value(s) in '{col}' to [{low}, {high}].")

    # 8. Profile IQR outliers (retained as plausible tail variance).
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
            "action": "retained (plausible tail variance; investigated, not dropped)",
        }

    # 9. Final dtype normalization.
    for col in NUMERIC_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise").astype(float)
    for col in ("Internship_Experience", TARGET_COL):
        cleaned[col] = cleaned[col].astype("string")

    # Validate final target labels.
    valid_target = set(cleaned[TARGET_COL].dropna().unique())
    if not valid_target.issubset(VALID_BINARY_LABELS):
        raise ValueError(f"Unexpected target values found: {valid_target}")

    report["cleaned_shape"] = [int(cleaned.shape[0]), int(cleaned.shape[1])]
    report["dtypes_after"] = {col: str(dtype) for col, dtype in cleaned.dtypes.items()}
    report["missing_values_after"] = {k: int(v) for k, v in cleaned.isna().sum().items()}
    report["duplicate_rows_after"] = int(cleaned.duplicated().sum())
    report["target_distribution"] = {
        str(k): int(v) for k, v in cleaned[TARGET_COL].value_counts().items()
    }
    report["target_positive_rate_pct"] = round(
        100.0 * float((cleaned[TARGET_COL] == "Yes").mean()), 2
    )

    if save_outputs:
        cleaned.to_csv(CLEANED_DATA_PATH, index=False)
        report_path = METRICS_DIR / "data_quality_report.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return cleaned, report


if __name__ == "__main__":
    raw_df = load_raw_data()
    _, quality_report = clean_and_validate(raw_df)
    print(json.dumps(quality_report, indent=2))
