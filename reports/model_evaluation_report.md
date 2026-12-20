# PlacementIQ — Automated Model Evaluation Report

> **Synthetic Data Notice:** All metrics below were generated on synthetic student placement data
> (`college_student_placement_dataset.csv`). They do **not** represent real-world placement probabilities.

- **Model version:** `2.0.0`
- **Selection criterion:** 5-fold Stratified CV F1-score on training split only (tie-break: CV ROC-AUC)
- **Selected best model (by CV F1):** **Random Forest** (`random_forest`)
- **Train / Test split:** `8000` / `2000` (stratified, `random_state=42`)
- **Duplicate engineered feature rows:** `0`

## Cross-Validation & Held-Out Test Metrics

| Model | Calibration | Best Params | CV F1 (Mean ± Std) | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier (Cal) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | sigmoid | `C=1.0` | 0.6589 ± 0.0076 | 0.9405 | 0.9030 | 0.7828 | 0.5753 | 0.6632 | 0.9455 | 0.7787 | 0.068285 |
| Decision Tree | isotonic | `max_depth=6, min_samples_leaf=5` | 0.9936 ± 0.0048 | 0.9984 | 0.9995 | 1.0000 | 0.9970 | 0.9985 | 0.9985 | 0.9975 | 0.000847 |
| Random Forest | isotonic | `max_depth=12, min_samples_leaf=2` | 0.9974 ± 0.0028 | 1.0000 | 0.9985 | 0.9940 | 0.9970 | 0.9955 | 1.0000 | 1.0000 | 0.000789 |

## IQ Feature Ablation Experiment

Removing IQ drops Random Forest 5-fold CV F1 from 0.9970 to 0.6364 (delta = -0.3606). In this synthetic dataset, IQ is part of the data-generation threshold rules, so retaining it is necessary to study the dataset accurately. However, IQ should NOT be assumed to measure real-world employability in institutional deployments.

| Model | Variant | # Features | CV F1 | CV ROC-AUC | Test F1 | Test PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| `logistic_regression` | `with_iq` | 13 | 0.6589 | 0.9405 | 0.6811 | 0.7785 |
| `logistic_regression` | `without_iq` | 12 | 0.5425 | 0.8789 | 0.5601 | 0.6500 |
| `random_forest` | `with_iq` | 13 | 0.9970 | 1.0000 | 0.9970 | 1.0000 |
| `random_forest` | `without_iq` | 12 | 0.6364 | 0.9211 | 0.6281 | 0.7810 |
