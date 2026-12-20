# PlacementIQ — Automated Model Evaluation Report

> **Synthetic Data Notice:** All metrics below were generated on synthetic student placement data
> (`college_student_placement_dataset.csv`). They do **not** represent real-world placement probabilities.

- **Model version:** `2.0.0`
- **Dataset type:** `synthetic`
- **Calibration status:** `calibrated`
- **Selection criterion:** 5-fold Stratified CV F1-score on training split only (tie-break: CV ROC-AUC)
- **Selected best model (by CV F1):** **Random Forest** (`random_forest`)
- **Train / Test split:** `8000` / `2000` (stratified, `random_state=42`)
- **Duplicate engineered feature rows:** `0`

## Nested Cross-Validation (5 Outer × 3 Inner Folds, Training Split Only)

Preprocessing and hyperparameter tuning run strictly inside each outer training fold (zero outer-fold leakage). Full fold-wise metrics are saved in `reports/nested_cv_results.json`.

| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | PR-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8485 ± 0.0062 | 0.5264 ± 0.0126 | 0.8802 ± 0.0199 | 0.6585 ± 0.0076 | 0.9406 ± 0.0042 | 0.7881 ± 0.0106 |
| Decision Tree | 0.9980 ± 0.0015 | 0.9918 ± 0.0072 | 0.9962 ± 0.0048 | 0.9940 ± 0.0043 | 0.9985 ± 0.0019 | 0.9975 ± 0.0031 |
| Random Forest | 0.9991 ± 0.0009 | 0.9993 ± 0.0015 | 0.9955 ± 0.0060 | 0.9973 ± 0.0028 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## Tuned 5-Fold CV & Held-Out Test Metrics

| Model | Calibration | Best Params | Tuned CV F1 (Mean ± Std) | Tuned CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier (Cal) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | sigmoid | `C=1.0` | 0.6589 ± 0.0076 | 0.9405 | 0.9030 | 0.7828 | 0.5753 | 0.6632 | 0.9455 | 0.7787 | 0.068285 |
| Decision Tree | isotonic | `max_depth=6, min_samples_leaf=5` | 0.9936 ± 0.0048 | 0.9984 | 0.9995 | 1.0000 | 0.9970 | 0.9985 | 0.9985 | 0.9975 | 0.000847 |
| Random Forest | isotonic | `max_depth=12, min_samples_leaf=2` | 0.9974 ± 0.0028 | 1.0000 | 0.9985 | 0.9940 | 0.9970 | 0.9955 | 1.0000 | 1.0000 | 0.000789 |

## Probability Calibration Summary

Dedicated calibration data is saved in `reports/calibration_results.json`. Calibration method is chosen strictly by lowest 5-fold CV Brier score on the training split.

| Model | Method | CV Brier (Raw) | CV Brier (Sigmoid) | CV Brier (Isotonic) | Test Brier (Raw) | Test Brier (Cal) |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | sigmoid | 0.104010 | 0.068552 | 0.068598 | 0.093170 | 0.068285 |
| Decision Tree | isotonic | 0.001351 | 0.001675 | 0.001292 | 0.000500 | 0.000847 |
| Random Forest | isotonic | 0.003123 | 0.000884 | 0.000751 | 0.003250 | 0.000789 |

## IQ Feature Ablation Experiment

Removing IQ drops Random Forest 5-fold CV F1 from 0.9970 to 0.6364 (delta = -0.3606). In this synthetic dataset, IQ is part of the data-generation threshold rules, so retaining it is necessary to study the dataset accurately. However, IQ should NOT be assumed to measure real-world employability in institutional deployments.

| Model | Variant | # Features | CV F1 | CV ROC-AUC | Test F1 | Test PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| `logistic_regression` | `with_iq` | 13 | 0.6589 | 0.9405 | 0.6811 | 0.7785 |
| `logistic_regression` | `without_iq` | 12 | 0.5425 | 0.8789 | 0.5601 | 0.6500 |
| `random_forest` | `with_iq` | 13 | 0.9970 | 1.0000 | 0.9970 | 1.0000 |
| `random_forest` | `without_iq` | 12 | 0.6364 | 0.9211 | 0.6281 | 0.7810 |
