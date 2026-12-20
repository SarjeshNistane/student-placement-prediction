"""End-to-end reproducible ML pipeline runner."""

from __future__ import annotations

from src.data_cleaning import clean_and_validate, load_raw_data
from src.eda import run_eda
from src.explainability import generate_global_shap_artifacts
from src.monitoring import run_monitoring_demo
from src.train_and_evaluate import train_and_evaluate


def main() -> None:
    print("[1/6] Loading raw dataset...")
    raw_df = load_raw_data()
    print(f"      Loaded {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns.")

    print("[2/6] Cleaning & validating data (nullable strings, safe imputation, bounds check)...")
    cleaned_df, quality = clean_and_validate(raw_df)
    print(
        f"      Cleaned shape: {cleaned_df.shape[0]:,} rows x {cleaned_df.shape[1]} cols | "
        f"Positive class (Placed): {quality['target_positive_rate_pct']}%"
    )

    print("[3/6] Running Exploratory Data Analysis...")
    eda_summary = run_eda(cleaned_df)
    top_corr = list(eda_summary["target_correlations"].items())[:3]
    print(f"      Top correlations with Placement: {top_corr}")

    print("[4/6] Tuning, CV-selecting, calibrating & evaluating models (+ IQ ablation)...")
    model_summary = train_and_evaluate(cleaned_df)
    print(f"      Selected best model (by 5-fold CV F1): {model_summary['best_model']} ({model_summary['best_model_id']})")
    for name, info in model_summary["models"].items():
        cv_m = info["cv_5fold"]
        te_m = info["test_metrics"]
        print(
            f"      - {name:20s} | CV F1={cv_m['f1_mean']:.4f} | Test F1={te_m['f1_score']:.4f} | "
            f"ROC-AUC={te_m['roc_auc']:.4f} | PR-AUC={te_m['pr_auc']:.4f} | "
            f"Brier={te_m['brier_score']:.6f} ({info['calibration']['method']})"
        )

    print("[5/6] Generating SHAP global explainability artifacts...")
    shap_summary = generate_global_shap_artifacts(cleaned_df)
    top_shap = list(shap_summary["mean_abs_shap"].items())[:3]
    print(f"      Top mean |SHAP| features: {top_shap}")

    print("[6/6] Running data-drift monitoring demonstration (train vs. held-out test)...")
    drift = run_monitoring_demo(cleaned_df)
    print(f"      Drifted features by PSI (>=0.10): {drift['drifted_features_by_psi']}")

    print("Pipeline complete. Artifacts saved to data/processed/, models/, outputs/, reports/, and docs/.")


if __name__ == "__main__":
    main()
