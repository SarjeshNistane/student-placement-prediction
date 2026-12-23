"""Explainable AI (SHAP) module for global and single-student explanations.

Note: SHAP values describe *model behavior* on the synthetic dataset—they do NOT
prove causal influence or measure a student's inherent employability.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    MODEL_REGISTRY,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_directories,
)
from src.feature_engineering import ENGINEERED_FEATURE_COLS, prepare_training_data


def _extract_positive_shap_values(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output shape across binary classifiers and SHAP versions."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _extract_base_value(expected_value: Any) -> float:
    if isinstance(expected_value, (list, np.ndarray)):
        arr = np.asarray(expected_value, dtype=float).ravel()
        return float(arr[1] if len(arr) > 1 else arr[0])
    return float(expected_value)


def _unwrap_first_fold_pipeline(model: Any):
    """Extract the first base sklearn Pipeline from a CalibratedClassifierCV."""
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        return model.calibrated_classifiers_[0].estimator
    return model


def generate_global_shap_artifacts(
    df: pd.DataFrame | None = None,
    sample_size: int = 300,
) -> dict[str, Any]:
    """Compute global SHAP values for the Random Forest model and save summary/bar/waterfall plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    ensure_directories()
    if df is None:
        df = pd.read_csv(CLEANED_DATA_PATH)

    X, _ = prepare_training_data(df, feature_cols=ENGINEERED_FEATURE_COLS)
    X_sample = X.sample(n=min(sample_size, len(X)), random_state=RANDOM_STATE).reset_index(drop=True)

    rf_artifact = MODELS_DIR / MODEL_REGISTRY["random_forest"]["artifact"]
    if not rf_artifact.exists():
        raise FileNotFoundError(f"Random Forest artifact missing at {rf_artifact}. Run training first.")

    cal_rf = joblib.load(rf_artifact)
    base_pipe = _unwrap_first_fold_pipeline(cal_rf)
    prep = base_pipe.named_steps["prep"]
    clf = base_pipe.named_steps["clf"]

    X_trans = pd.DataFrame(prep.transform(X_sample), columns=ENGINEERED_FEATURE_COLS)
    explainer = shap.TreeExplainer(clf)
    raw_sv = explainer.shap_values(X_trans)
    sv_pos = _extract_positive_shap_values(raw_sv)
    base_val = _extract_base_value(explainer.expected_value)

    mean_abs = pd.Series(np.abs(sv_pos).mean(axis=0), index=ENGINEERED_FEATURE_COLS).sort_values(ascending=False)

    # 1. Global SHAP summary (beeswarm) plot.
    plt.figure(figsize=(9.5, 6))
    shap.summary_plot(sv_pos, X_trans, show=False)
    plt.title("SHAP Summary Plot — Random Forest (Synthetic Data, n=300)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    for dest in (REPORTS_DIR / "shap_summary.png", FIGURES_DIR / "12_shap_summary.png"):
        plt.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global SHAP bar plot.
    plt.figure(figsize=(9, 5.5))
    ordered = mean_abs.sort_values(ascending=True)
    plt.barh(ordered.index.str.replace("_", " "), ordered.values, color="#0f766e")
    plt.xlabel("Mean |SHAP value| (impact on model output)")
    plt.title("Global SHAP Feature Impact — Random Forest", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    for dest in (REPORTS_DIR / "shap_bar.png", FIGURES_DIR / "13_shap_bar.png"):
        plt.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Sample individual waterfall plot.
    exp_one = shap.Explanation(
        values=sv_pos[0],
        base_values=base_val,
        data=X_trans.iloc[0].values,
        feature_names=[c.replace("_", " ") for c in ENGINEERED_FEATURE_COLS],
    )
    plt.figure(figsize=(9, 5.2))
    shap.plots.waterfall(exp_one, show=False)
    plt.title("Example Individual SHAP Waterfall Explanation", fontsize=11.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()

    summary = {
        "model_explained": "Random Forest (first CV fold base estimator inside CalibratedClassifierCV)",
        "sample_size": int(len(X_sample)),
        "base_value": round(base_val, 4),
        "mean_abs_shap": mean_abs.round(4).to_dict(),
        "note": (
            "SHAP values explain how features contribute to model predictions on synthetic data; "
            "they represent statistical associations learned by the model, not causal effects."
        ),
    }
    with (REPORTS_DIR / "shap_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def explain_single_prediction(model: Any, model_id: str, features_df: pd.DataFrame) -> dict[str, Any]:
    """Return top positive and negative SHAP contributions for one student row."""
    base_pipe = _unwrap_first_fold_pipeline(model)
    prep = base_pipe.named_steps["prep"]
    clf = base_pipe.named_steps["clf"]
    X_trans = pd.DataFrame(prep.transform(features_df[ENGINEERED_FEATURE_COLS]), columns=ENGINEERED_FEATURE_COLS)

    if model_id in ("random_forest", "decision_tree"):
        import shap

        explainer = shap.TreeExplainer(clf)
        sv = _extract_positive_shap_values(explainer.shap_values(X_trans))[0]
        base_val = _extract_base_value(explainer.expected_value)
    else:
        # Exact linear contribution in standardized space: coef * x_scaled.
        coef = clf.coef_[0]
        sv = coef * X_trans.iloc[0].values
        base_val = float(clf.intercept_[0])

    contributions = sorted(
        [
            {
                "feature": feat,
                "value": round(float(features_df[feat].iloc[0]), 3),
                "contribution": round(float(val), 4),
                "direction": "increases_placed_score" if val >= 0 else "decreases_placed_score",
            }
            for feat, val in zip(ENGINEERED_FEATURE_COLS, sv)
        ],
        key=lambda d: abs(d["contribution"]),
        reverse=True,
    )
    return {
        "model_id": model_id,
        "method": "TreeSHAP (exact)" if model_id in ("random_forest", "decision_tree") else "Linear log-odds contribution (coef * scaled_x)",
        "base_value": round(base_val, 4),
        "top_contributions": contributions[:8],
        "note": "Explains model behavior on synthetic data; not a causal explanation of employability.",
    }


if __name__ == "__main__":
    result = generate_global_shap_artifacts()
    print(json.dumps(result, indent=2))
