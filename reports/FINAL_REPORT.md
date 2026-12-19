# Student Performance & Placement Prediction — Final Report

## 1. Executive Summary

This project implements an end-to-end machine learning pipeline to predict campus placement outcomes (`Placed` vs `Not Placed`) using academic performance, cognitive metrics, communication skills, extracurricular scores, internships, and projects completed across **10,000 student records** from **100 colleges**.

On the stratified held-out test set (`n = 2,000`, 16.59% positive class), **Random Forest** achieved the strongest performance (**Accuracy: 0.9990, Precision: 1.0000, Recall: 0.9940, F1-Score: 0.9970, ROC-AUC: 1.0000**), substantially outperforming the linear baseline (**Logistic Regression: F1 = 0.6811, ROC-AUC = 0.9455**).

---

## 2. Dataset & Data Cleaning Findings

- **Source**: Public `college_student_placement_dataset.csv` (`10,000` rows × `10` columns, `100` unique colleges).
- **Missing values**: `0` missing values before and after cleaning.
- **Duplicates**: `0` exact duplicate rows.
- **Label consistency**: `0` inconsistent categorical labels after stripping whitespace and standardizing casing.
- **Range violation fixed**: **249 records** had `CGPA` values exceeding `10.0` (max before cleaning: `10.46`, min: `4.54`). All values were clipped to the valid `[0.0, 10.0]` scale.
- **Outliers**: Using the 1.5 × IQR rule, **61 records (0.61%)** in `IQ` fell outside `[57.5, 141.5]` (range `41–158`). Because those represent plausible tail variance rather than corruption, they were retained.
- **Class imbalance**: `Not Placed` = **8,341 (83.41%)**, `Placed` = **1,659 (16.59%)**. Addressed via stratified splitting, 5-fold stratified cross-validation, and `class_weight="balanced"`.

---

## 3. Exploratory Data Analysis (EDA) Highlights

- **Top linear correlations with `Placement`**:
  1. `Communication_Skills`: **+0.3232**
  2. `CGPA`: **+0.3219**
  3. `Prev_Sem_Result`: **+0.3179**
  4. `IQ`: **+0.2859**
  5. `Projects_Completed`: **+0.2175**
- **Near-zero marginal correlation features**:
  - `Extra_Curricular_Score` (`-0.0047`), `Internship_Binary` (`-0.0058`), `Academic_Performance` (`-0.0149`).
- **Strong non-linear threshold effect (`Projects_Completed`)**:
  - `0` projects: **2.67%** placed
  - `1` project: **2.05%** placed
  - `2` projects: **24.21%** placed
  - `3` projects: **23.91%** placed
  - `4` projects: **22.50%** placed
  - `5` projects: **23.74%** placed
- **Internship marginal placement rate**: `No` = **16.77%** vs `Yes` = **16.32%**.

Visualizations generated in `outputs/figures/`:
- `01_target_distribution.png`
- `02_feature_distributions.png`
- `03_correlation_heatmap.png`
- `04_placement_drivers.png`
- `05_key_feature_boxplots.png`

---

## 4. Feature Engineering

To avoid overfitting on high-cardinality identifiers, `College_ID` was excluded from model training. The pipeline constructs **5 domain features** (shared between training and FastAPI inference via `src/feature_engineering.py` to prevent training–serving skew):

| Feature | Formula | Rationale |
|---|---|---|
| `Internship_Binary` | `1` if `Yes` else `0` | Deterministic binary encoding |
| `Academic_Momentum` | `CGPA - Prev_Sem_Result` | Captures upward/downward academic trend |
| `Avg_Academic_Score` | `(CGPA + Prev_Sem_Result) / 2` | Composite academic standing |
| `Skill_Index` | `(Communication_Skills + Extra_Curricular_Score) / 2` | Composite soft-skills proxy |
| `Practical_Exposure` | `Projects_Completed + 2 * Internship_Binary` | Combined hands-on readiness |
| `CGPA_x_Comm` | `CGPA * Communication_Skills` | Interaction of strong academics + communication |

---

## 5. Model Comparison (5-Fold CV & Held-Out Test Set)

Training split: `8,000` rows | Test split: `2,000` rows (stratified, `random_state=42`).

| Model | CV Accuracy (Mean) | CV F1 (Mean ± Std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8488 | 0.6589 ± 0.0076 | 0.8670 | 0.5657 | 0.8554 | 0.6811 | 0.9455 |
| Decision Tree | 0.9975 | 0.9925 ± 0.0027 | 0.9965 | 0.9822 | 0.9970 | 0.9895 | 0.9985 |
| **Random Forest** | **0.9990** | **0.9970 ± 0.0026** | **0.9990** | **1.0000** | **0.9940** | **0.9970** | **1.0000** |

**Confusion Matrices (Test Set, `[TN, FP; FN, TP]`)**:
- Logistic Regression: `[[1450, 218], [48, 284]]`
- Decision Tree: `[[1662, 6], [1, 331]]`
- Random Forest: `[[1668, 0], [2, 330]]`

**Top 5 Random Forest Feature Importances**:
1. `IQ` — **0.3042**
2. `CGPA_x_Comm` (engineered) — **0.1704**
3. `Communication_Skills` — **0.1414**
4. `CGPA` — **0.1010**
5. `Projects_Completed` — **0.0991**

Evaluation charts generated in `outputs/figures/`:
- `06_model_comparison.png`
- `07_confusion_matrices.png`
- `08_roc_curves.png`
- `09_feature_importance.png`

---

## 6. Key Insights & Model Limitations

### Why Tree Models Substantially Outperform Logistic Regression
Logistic Regression achieves strong ranking (`ROC-AUC = 0.9455`) but struggles with precision (`0.5657`), producing **218 false positives**. By contrast, Decision Tree and Random Forest achieve near-perfect separation. This indicates the underlying placement label is governed by **non-linear, axis-aligned threshold rules** (e.g., simultaneously clearing minimum cutoffs in `IQ`, `CGPA`, `Communication_Skills`, and `Projects_Completed >= 2`).

### Model Limitations (Important Production Caveat)
1. **Synthetic / rule-governed data signal**: Near-100% accuracy (`0.9990`) and `1.0000` AUC are classic indicators that this public dataset was generated from clean threshold rules. Real-world campus placement data contains substantial unobserved variance (coding tests, interview performance, resume quality, branch/degree, market cycles) and will typically yield lower, noisier metrics.
2. **Missing domain features**: Features such as degree/branch, specific technical skills (Python, SQL, DSA), coding assessment scores, and recruiter tier are not present in this dataset.
3. **Unmeasured causal effect of internships**: In this dataset, `Internship_Experience` shows virtually zero correlation with placement (`-0.0058`). In real recruiting pipelines, internships are typically a strong positive signal, so model insights should **not** be used to advise students to skip internships.
4. **Fairness & threshold sensitivity**: Any real-world deployment must audit prediction equity across colleges/demographics and validate probability calibration on live cohort data before informing student interventions.

---

## 7. Next Steps for Production Readiness

- Collect historical real-world institutional placement records including technical skills, branch, mock-interview ratings, and offer packages.
- Add probability calibration checks and SHAP/permutation explanations per student so placement cells can provide actionable mentoring.
- Monitor drift across recruiting cycles (annual retraining with temporal train/test splits).
