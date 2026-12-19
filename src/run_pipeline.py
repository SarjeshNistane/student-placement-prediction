"""End-to-end pipeline runner (Steps 2-6 of the project workflow)."""

from __future__ import annotations

from src.data_cleaning import clean_and_validate, load_raw_data
from src.eda import run_eda
from src.train_and_evaluate import train_and_evaluate


def main() -> None:
    print("[1/4] Loading raw dataset...")
    raw_df = load_raw_data()
    print(f"      Loaded {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns.")

    print("[2/4] Cleaning & validating data...")
    cleaned_df, quality = clean_and_validate(raw_df)
    print(
        f"      Cleaned shape: {cleaned_df.shape[0]:,} rows x {cleaned_df.shape[1]} cols | "
        f"Positive class (Placed): {quality['target_positive_rate_pct']}%"
    )

    print("[3/4] Running Exploratory Data Analysis (generating 5 charts)...")
    eda_summary = run_eda(cleaned_df)
    top_corr = list(eda_summary["target_correlations"].items())[:3]
    print(f"      Top correlations with Placement: {top_corr}")

    print("[4/4] Training & evaluating Logistic Regression, Decision Tree, Random Forest...")
    model_summary = train_and_evaluate(cleaned_df)
    print(f"      Best model: {model_summary['best_model']}")
    for name, info in model_summary["models"].items():
        m = info["test_metrics"]
        print(
            f"      - {name:20s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | AUC={m['roc_auc']:.4f}"
        )

    print("Pipeline complete. Artifacts saved to data/processed/, models/, and outputs/.")


if __name__ == "__main__":
    main()
