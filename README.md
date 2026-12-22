<div align="center">

# PlacementIQ
### Student Performance & Placement Prediction

*End-to-end, leak-free ML lifecycle with calibrated multi-model routing, SHAP explainability, batch CSV scoring & drift monitoring*

<p>
  <a href="https://sarjeshnistane.github.io/student-placement-prediction/">
    <img src="https://img.shields.io/badge/Live_Demo-GitHub_Pages-0F766E?style=flat-square&logo=github" alt="Live Demo" />
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  </a>
  <a href="https://scikit-learn.org/">
    <img src="https://img.shields.io/badge/Scikit--learn-1.7-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn 1.7" />
  </a>
  <a href="https://fastapi.tiangolo.com/">
    <img src="https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  </a>
  <a href="tests/">
    <img src="https://img.shields.io/badge/pytest-25_passed-059669?style=flat-square&logo=pytest&logoColor=white" alt="pytest 25 passed" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="License: MIT" />
  </a>
</p>

<p>
  <a href="https://sarjeshnistane.github.io/student-placement-prediction/"><strong>Launch Live Demo ↗</strong></a>
  &nbsp;·&nbsp;
  <a href="#engineering--ml-rigor-highlights"><strong>ML Rigor</strong></a>
  &nbsp;·&nbsp;
  <a href="#model-evaluation-results-v200--synthetic-data"><strong>Evaluation & Ablation</strong></a>
  &nbsp;·&nbsp;
  <a href="#api-endpoints"><strong>API Docs</strong></a>
  &nbsp;·&nbsp;
  <a href="#quickstart--commands"><strong>Quickstart</strong></a>
</p>

</div>

---

An end-to-end, leak-free Data Science and Machine Learning web application demonstrating the complete ML lifecycle: schema validation & cleaning, exploratory data analysis, shared domain feature engineering, `StratifiedKFold` cross-validation, `GridSearchCV` tuning, CV-only model selection, probability calibration (`CalibratedClassifierCV`), IQ feature ablation, **SHAP explainability**, **CSV batch prediction**, **data-drift monitoring (PSI + KS test)**, FastAPI serving with genuine multi-model routing, and automated `pytest` tests.

> [!IMPORTANT]
> **Synthetic Data Notice:** This project uses synthetic student placement data (`college_student_placement_dataset.csv`, 10,000 simulated rows across 100 college IDs) for educational and experimental purposes. Its predictions and reported metrics must **not** be interpreted as real-world placement probabilities or used for actual recruitment decisions.

---

## Live Demo vs. Local FastAPI Backend

| Deployment Mode | Access | Capabilities & Routing |
| :--- | :--- | :--- |
| **GitHub Pages** *(Static Browser Mode)* | [Live Demo ↗](https://sarjeshnistane.github.io/student-placement-prediction/) | Runs exact exported **Logistic Regression** and **Decision Tree** parameters (`docs/models_browser.json`) in the browser. Clearly marks **Random Forest (200 trees)**, CSV batch scoring, and SHAP `/explain` as requiring the live FastAPI Python backend. |
| **Local FastAPI Backend** *(Full Python Stack)* | `http://127.0.0.1:8000` | Serves all three calibrated scikit-learn pipelines (`logistic_regression`, `decision_tree`, `random_forest`) with genuine allowlisted routing on `POST /predict`, `POST /explain`, `POST /predict/batch`, and `POST /monitor/drift`. |

---

## Engineering & ML Rigor Highlights

- **Hardened Data Cleaning (`src/data_cleaning.py`):** Uses Pandas nullable `string` dtype and normalizes missing placeholders (`""`, `"nan"`, `"null"`, `"n/a"`, `"?"`, etc.) to `pd.NA` *before* imputation—preventing the classic `astype(str)` bug that turns `NaN` into `"nan"`. Clips 249 `CGPA` domain violations (`> 10.0`, max `10.46`) and profiles 61 `IQ` IQR outliers (retained as plausible tail variance).
- **Zero Training–Serving Skew (`src/feature_engineering.py`, `src/preprocessing.py`):** Shared feature engineering (`Academic_Momentum`, `Avg_Academic_Score`, `Skill_Index`, `Practical_Exposure`, `CGPA_x_Comm`) preserves `NaN` values so `SimpleImputer` and `StandardScaler` inside `ColumnTransformer` learn parameters strictly from training folds.
- **Leak-Free Model Selection (`src/train_and_evaluate.py`):** `GridSearchCV` tunes hyperparameters on the 8,000-row training split using 5-fold `StratifiedKFold`. Model selection uses **ONLY 5-fold CV F1-score** (tie-break: CV ROC-AUC)—never the held-out 2,000-row test set.
- **Probability Calibration:** Evaluates raw vs. `sigmoid` vs. `isotonic` calibration strictly via CV Brier score on training data (`CalibratedClassifierCV`).
- **Explainable AI (`src/explainability.py`):** Global TreeSHAP summary/bar/waterfall plots plus per-student SHAP/linear contributions via `POST /explain`.
- **Feature Importance Clarity:** Compares **Impurity (MDI)**, **Permutation (test F1 drop)**, and **SHAP (mean |value|)** separately—clearly documenting that all measure *association*, not causation.
- **IQ Feature Ablation (`reports/iq_ablation.json`):** Quantifies how removing `IQ` drops Random Forest 5-fold CV F1 from `0.9970` to `0.6364` (`-0.3606`), proving `IQ` is embedded in the synthetic dataset's generation rules while warning against assuming IQ reflects real-world employability.
- **Data-Drift Monitoring Demo (`src/monitoring.py`):** Population Stability Index (**PSI**), two-sample **Kolmogorov-Smirnov test**, and categorical distribution shift checks against the training reference split (`models/reference_stats.json`).

---

## Model Evaluation Results (v2.0.0 — Synthetic Data)

- **Selection Criterion:** 5-fold Stratified CV F1-score on training split only (`n = 8,000`, `random_state=42`).
- **Selected Winner by CV F1:** **Random Forest (`0.9974 ± 0.0028`)**.

| Model | Calibration | Best Params | CV F1 (Mean ± Std) | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier (Cal) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `sigmoid` | `C=1.0` | `0.6589 ± 0.0076` | `0.9405` | `0.9030` | `0.7828` | `0.5753` | `0.6632` | `0.9455` | `0.7787` | `0.068285` |
| Decision Tree | `isotonic` | `max_depth=6, min_samples_leaf=5` | `0.9936 ± 0.0048` | `0.9984` | `0.9995` | `1.0000` | `0.9970` | `0.9985` | `0.9985` | `0.9975` | `0.000847` |
| **Random Forest (Selected)** | `isotonic` | `max_depth=12, min_samples_leaf=2` | **`0.9974 ± 0.0028`** | **`1.0000`** | `0.9985` | `0.9940` | `0.9970` | `0.9955` | **`1.0000`** | **`1.0000`** | **`0.000789`** |

> [!NOTE]
> **Why CV-Based Selection Matters:** On this single 2,000-row test split, Decision Tree happened to edge Random Forest by `+0.0030` F1 (`0.9985` vs. `0.9955`), whereas Random Forest won on **5-fold CV F1 (`0.9974` vs. `0.9936`)**, **ROC-AUC (`1.0000`)**, **PR-AUC (`1.0000`)**, and **Brier Score (`0.000789`)**.

### IQ Feature Ablation (`reports/iq_ablation.json`)

| Model | Variant | # Features | CV F1 | CV ROC-AUC | Test F1 | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | `with_iq` | `13` | `0.6589` | `0.9405` | `0.6811` | `0.7785` |
| `logistic_regression` | `without_iq` | `12` | `0.5425` | `0.8789` | `0.5601` | `0.6500` |
| `random_forest` | `with_iq` | `13` | `0.9970` | `1.0000` | `0.9970` | `1.0000` |
| `random_forest` | `without_iq` | `12` | `0.6364` | `0.9211` | `0.6281` | `0.7810` |

---

## Project Structure

```text
student-placement-prediction/
├── api/
│   └── app.py                        # FastAPI REST API (multi-model, SHAP, batch CSV, drift)
├── data/
│   ├── raw/                          # Original 10,000-row synthetic CSV
│   └── processed/                    # Validated & cleaned CSV
├── docs/                             # GitHub Pages static demo
│   ├── index.html
│   ├── models_browser.json           # Exact exported LogReg & Decision Tree parameters
│   ├── model_tree.json
│   └── metrics/
├── models/
│   ├── logistic_regression.joblib    # Calibrated pipeline
│   ├── decision_tree.joblib          # Calibrated pipeline
│   ├── random_forest.joblib          # Calibrated pipeline (CV winner)
│   ├── best_placement_model.joblib
│   ├── model_metadata.json
│   ├── models_registry.json
│   └── reference_stats.json          # Training-split drift reference
├── outputs/
│   ├── figures/                      # EDA, ROC, PR, calibration & SHAP charts
│   └── metrics/                      # Data quality, EDA & model JSON
├── reports/
│   ├── model_evaluation.json
│   ├── model_comparison.csv
│   ├── model_evaluation_report.md
│   ├── iq_ablation.json
│   ├── shap_summary.json
│   ├── drift_report.json
│   └── *.png                         # Confusion, ROC, PR, calibration & SHAP plots
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train_and_evaluate.py
│   ├── explainability.py
│   ├── monitoring.py
│   └── run_pipeline.py
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_feature_engineering.py
│   ├── test_models.py
│   ├── test_api.py
│   └── test_integration.py
├── web/
│   └── index.html                    # Interactive dashboard served by FastAPI
├── run_app.bat                       # One-click Windows local launcher
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart & Commands

```bash
# 1. Clone and install dependencies
git clone [https://github.com/SarjeshNistane/student-placement-prediction.git](https://github.com/SarjeshNistane/student-placement-prediction.git)
cd student-placement-prediction
pip install -r requirements.txt

# 2. Run the full reproducible ML pipeline (cleaning, EDA, tuning, calibration, SHAP, drift)
python -m src.run_pipeline

# 3. Run the automated test suite (25 tests)
python -m pytest -v

# 4. Launch the FastAPI server + dashboard
uvicorn api.app:app --reload
# (On Windows, you can also double-click run_app.bat)
```

- **Interactive Dashboard:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | API readiness, available model artifacts, and version |
| `GET` | `/models` | Supported models, calibration methods, CV & test metrics |
| `GET` | `/model-info` | Metadata for the CV-selected best model |
| `GET` | `/dashboard-data` | Combined evaluation, EDA, quality, ablation, SHAP & drift JSON |
| `POST` | `/predict` | Single-student prediction routed through requested `model` allowlist |
| `POST` | `/explain` | Top positive/negative SHAP (or linear) feature contributions |
| `POST` | `/predict/batch` | CSV batch scoring (max 2 MB, row validation, downloadable CSV) |
| `POST` | `/monitor/drift` | PSI, KS-test & category shift check against training reference |

### Example `POST /predict`

**Request:**
```json
{
  "IQ": 115,
  "Prev_Sem_Result": 8.2,
  "CGPA": 8.6,
  "Academic_Performance": 8,
  "Internship_Experience": "Yes",
  "Extra_Curricular_Score": 7,
  "Communication_Skills": 8,
  "Projects_Completed": 3,
  "model": "random_forest"
}
```

**Response:**
```json
{
  "prediction": "Placed",
  "probability": 99.9,
  "placement_probability_pct": 99.9,
  "model_id": "random_forest",
  "model_used": "Random Forest",
  "model_version": "2.0.0",
  "calibration_method": "isotonic",
  "synthetic_data_notice": "Synthetic student data used for educational/experimental purposes only; outputs are not real-world placement probabilities."
}
```

---

## Limitations & Future Improvements

1. **Synthetic Data:** Real-world placement datasets are far noisier and depend on unmeasured variables (programming/DSA scores, Python/SQL proficiency, branch/degree, mock interviews, recruiter tier, market conditions).
2. **No Causal Claims:** Correlations, `Projects_Completed` thresholds, and SHAP values reflect synthetic data-generation associations—not real-world causal advice.
3. **IQ Feature Suitability:** IQ should not be used in real hiring/placement tools; it is retained here solely because ablation showed it is embedded in this synthetic dataset's rule structure.
4. **Monitoring Scope:** Without live production traffic, `src/monitoring.py` operates as an educational demonstration comparing training distributions against the held-out test split or uploaded CSVs.

---

## Author

**Sarjesh Nistane** — [GitHub](https://github.com/SarjeshNistane)
