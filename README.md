# Student Performance & Placement Prediction

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-4f46e5?style=for-the-badge&logo=github)](https://sarjeshnistane.github.io/student-placement-prediction/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)](LICENSE)

An end-to-end machine learning web application that predicts student campus placement outcomes (`Placed` vs `Not Placed`) using academic performance, cognitive metrics, communication skills, extracurricular scores, internships, and completed projects across **10,000 student records** from **100 colleges**.

> **🚀 Live Interactive Demo:** [https://sarjeshnistane.github.io/student-placement-prediction/](https://sarjeshnistane.github.io/student-placement-prediction/)
> Runs 100% in the browser using an exported Scikit-learn Decision Tree (`docs/model_tree.json`), while the local FastAPI backend serves the full Random Forest pipeline (`models/best_placement_model.joblib`).

---

## Highlights & Engineering Practices

- **Data Validation & Cleaning (`src/data_cleaning.py`):** Zero missing values/duplicates; caught and clipped **249 `CGPA` domain violations** above `10.0` (max before cleaning: `10.46`); profiled **61 `IQ` IQR outliers** (`0.61%`) and retained them as plausible tail variance.
- **Imbalance-Aware Modeling:** Stratified 80/20 split, 5-fold stratified cross-validation, and `class_weight="balanced"` to handle the `16.59%` Placed vs `83.41%` Not Placed target distribution.
- **Zero Training–Serving Skew (`src/feature_engineering.py`):** Shared feature engineering module (`Academic_Momentum`, `Avg_Academic_Score`, `Skill_Index`, `Practical_Exposure`, `CGPA_x_Comm`) imported identically by both training and FastAPI serving.
- **Interactive Dashboard & API (`api/app.py`, `web/index.html`):** Real-time predictions, model switcher (`LogReg / Tree / RF`), live prediction history table, JSON payload inspector with one-click copy, filterable 9-chart gallery, and interactive 7-stage pipeline stepper.

---

## Model Evaluation Results (Held-Out Test Set, `n = 2,000`)

| Model | CV F1 (Mean ± Std) | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6589 ± 0.0076 | 0.8670 | 0.5657 | 0.8554 | 0.6811 | 0.9455 |
| Decision Tree | 0.9925 ± 0.0027 | 0.9965 | 0.9822 | 0.9970 | 0.9895 | 0.9985 |
| **Random Forest** | **0.9970 ± 0.0026** | **0.9990** | **1.0000** | **0.9940** | **0.9970** | **1.0000** |

> **Honest ML Caveat:** Near-perfect tree accuracy reflects crisp, non-linear threshold rules in this public synthetic dataset (e.g., placement jumps from **2.05%–2.67%** for `0–1` projects to **22.50%–24.21%** for `2+` projects). Real-world placement datasets are noisier and include unmeasured variables like branch, coding tests, and interview performance. See [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) for the full analysis.

---

## Key Visualizations

| Model Comparison | Confusion Matrices |
| :---: | :---: |
| ![Model Comparison](outputs/figures/06_model_comparison.png) | ![Confusion Matrices](outputs/figures/07_confusion_matrices.png) |

| Key Placement Drivers | Random Forest Feature Importance |
| :---: | :---: |
| ![Placement Drivers](outputs/figures/04_placement_drivers.png) | ![Feature Importance](outputs/figures/09_feature_importance.png) |

---

## Project Structure

```text
student-placement-prediction/
├── api/
│   └── app.py                        # FastAPI REST API + dashboard server
├── data/
│   ├── raw/                          # Original 10,000-row public CSV
│   └── processed/                    # Validated & cleaned CSV
├── docs/                             # GitHub Pages live static demo (in-browser inference)
│   ├── index.html
│   ├── model_tree.json               # Exported scikit-learn Decision Tree (2.8 KB)
│   ├── figures/
│   └── metrics/
├── models/
│   ├── best_placement_model.joblib   # Trained Random Forest pipeline
│   └── model_metadata.json
├── outputs/
│   ├── figures/                      # 9 EDA & evaluation PNG charts
│   └── metrics/                      # Data quality, EDA & model JSON reports
├── reports/
│   └── FINAL_REPORT.md               # Detailed findings & limitations
├── src/
│   ├── config.py                     # Paths, constants & random seed
│   ├── data_cleaning.py              # Validation, clipping & outlier profiling
│   ├── eda.py                        # Descriptive stats & 5 EDA charts
│   ├── feature_engineering.py        # Shared domain feature transforms
│   ├── train_and_evaluate.py         # Training, 5-fold CV, metrics & 4 eval charts
│   └── run_pipeline.py               # End-to-end orchestrator
├── web/
│   └── index.html                    # Interactive SaaS dashboard served by FastAPI
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Quickstart (Local)

```bash
# 1. Clone the repository
git clone https://github.com/SarjeshNistane/student-placement-prediction.git
cd student-placement-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the end-to-end ML pipeline
python -m src.run_pipeline

# 4. Launch the FastAPI server + interactive dashboard
uvicorn api.app:app --reload
```

Open **http://127.0.0.1:8000** for the dashboard or **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

### Example API Request (`POST /predict`)

```json
{
  "IQ": 115,
  "Prev_Sem_Result": 8.2,
  "CGPA": 8.6,
  "Academic_Performance": 8,
  "Internship_Experience": "Yes",
  "Extra_Curricular_Score": 7,
  "Communication_Skills": 8,
  "Projects_Completed": 3
}
```

```json
{
  "prediction": "Placed",
  "probability": 99.91,
  "placement_probability_pct": 99.91,
  "model_used": "Random Forest"
}
```

---

## Author

**Sarjesh Nistane** — [GitHub](https://github.com/SarjeshNistane)
