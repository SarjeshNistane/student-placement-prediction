"""Educational data-drift & model-monitoring module (PSI, KS test, category shift).

Note: Because no live production stream exists, comparisons against the held-out
test split or an uploaded CSV serve as a *monitoring demonstration*.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORICAL_COLS,
    CLEANED_DATA_PATH,
    MODELS_DIR,
    NUMERIC_COLS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
)

REFERENCE_STATS_PATH = MODELS_DIR / "reference_stats.json"


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from expected data."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(expected.min()), float(expected.max()) + 1e-6, min(bins + 1, 5))

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def _psi_status(psi: float) -> str:
    if psi < 0.1:
        return "no_significant_drift"
    if psi < 0.25:
        return "moderate_drift"
    return "significant_drift"


def save_reference_dataset_snapshot(train_df: pd.DataFrame) -> dict[str, Any]:
    """Persist reference summary distributions from training split only."""
    ensure_directories()
    snapshot: dict[str, Any] = {
        "row_count": int(len(train_df)),
        "numeric": {},
        "categorical": {},
    }
    for col in NUMERIC_COLS:
        if col not in train_df.columns:
            continue
        s = pd.to_numeric(train_df[col], errors="coerce").dropna()
        snapshot["numeric"][col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        }
    for col in CATEGORICAL_COLS:
        if col not in train_df.columns:
            continue
        vc = train_df[col].astype("string").str.strip().str.title().value_counts(normalize=True)
        snapshot["categorical"][col] = {str(k): round(float(v), 4) for k, v in vc.items()}

    with REFERENCE_STATS_PATH.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    return snapshot


def compare_distributions(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    label: str = "monitoring_demo",
) -> dict[str, Any]:
    """Compare feature distributions between reference training data and a new dataset."""
    numeric_drift: dict[str, Any] = {}
    categorical_drift: dict[str, Any] = {}
    drifted_features: list[str] = []

    for col in NUMERIC_COLS:
        if col not in reference_df.columns or col not in comparison_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        cur_vals = pd.to_numeric(comparison_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        psi = compute_psi(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals)
        status = _psi_status(psi)
        if status != "no_significant_drift":
            drifted_features.append(col)

        numeric_drift[col] = {
            "ref_mean": round(float(ref_vals.mean()), 4),
            "cur_mean": round(float(cur_vals.mean()), 4),
            "psi": psi,
            "psi_status": status,
            "ks_statistic": round(float(ks_res.statistic), 4),
            "ks_p_value": round(float(ks_res.pvalue), 4),
            "ks_significant_at_0_05": bool(ks_res.pvalue < 0.05),
        }

    for col in CATEGORICAL_COLS:
        if col not in reference_df.columns or col not in comparison_df.columns:
            continue
        ref_dist = reference_df[col].astype("string").str.strip().str.title().value_counts(normalize=True).to_dict()
        cur_dist = comparison_df[col].astype("string").str.strip().str.title().value_counts(normalize=True).to_dict()
        all_cats = sorted(set(ref_dist.keys()) | set(cur_dist.keys()))
        max_shift = max(abs(cur_dist.get(c, 0.0) - ref_dist.get(c, 0.0)) for c in all_cats) if all_cats else 0.0
        categorical_drift[col] = {
            "reference_distribution": {str(k): round(float(v), 4) for k, v in ref_dist.items()},
            "comparison_distribution": {str(k): round(float(v), 4) for k, v in cur_dist.items()},
            "max_abs_shift": round(float(max_shift), 4),
        }

    return {
        "mode": label,
        "reference_rows": int(len(reference_df)),
        "comparison_rows": int(len(comparison_df)),
        "drifted_features_by_psi": drifted_features,
        "numeric_drift": numeric_drift,
        "categorical_drift": categorical_drift,
        "interpretation": (
            "PSI < 0.10: stable | 0.10–0.25: moderate shift | >= 0.25: significant drift. "
            "Because no live production stream exists, this comparison is a monitoring demonstration."
        ),
    }


def run_monitoring_demo(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Save reference snapshot from training split and compare against held-out test split."""
    ensure_directories()
    if df is None:
        df = pd.read_csv(CLEANED_DATA_PATH)
    y = (df[TARGET_COL].astype("string").str.strip().str.lower() == "yes").astype(int)
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    save_reference_dataset_snapshot(train_df)
    report = compare_distributions(train_df, test_df, label="training_vs_held_out_test_demo")
    with (REPORTS_DIR / "drift_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(run_monitoring_demo(), indent=2))
