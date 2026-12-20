"""Leak-free ML training, tuning, CV-based selection, calibration, ablation, and reporting.

Key methodological guarantees:
  1. Model selection uses ONLY 5-fold Stratified CV on the training split.
     The held-out test split is untouched until final evaluation.
  2. All imputation and scaling live inside sklearn Pipeline/ColumnTransformer
     fitted strictly within training folds.
  3. Hyperparameter tuning (GridSearchCV) runs on the training split only.
  4. Probability calibration (CalibratedClassifierCV: sigmoid vs isotonic) is
     selected via CV Brier score on the training split only.
  5. All three calibrated model pipelines are serialized so FastAPI routes
     predictions through the exact model requested by the user.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BROWSER_MODELS_PATH,
    BROWSER_TREE_PATH,
    CLEANED_DATA_PATH,
    CV_FOLDS,
    DOCS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    MODELS_REGISTRY_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_REGISTRY,
    MODEL_VERSION,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_directories,
)
from src.feature_engineering import (
    ENGINEERED_FEATURE_COLS,
    ENGINEERED_FEATURE_COLS_NO_IQ,
    prepare_training_data,
)
from src.preprocessing import build_numeric_preprocessor

sns.set_theme(style="whitegrid")


def _build_base_specs(feature_cols: list[str]) -> dict[str, dict[str, Any]]:
    """Return model pipelines and compact hyperparameter search grids."""
    return {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_numeric_preprocessor(feature_cols, scale=True)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 0.5, 1.0, 5.0],
            },
        },
        "decision_tree": {
            "display_name": "Decision Tree",
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_numeric_preprocessor(feature_cols, scale=False)),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__max_depth": [4, 6, 8, 10],
                "clf__min_samples_leaf": [5, 10, 20],
            },
        },
        "random_forest": {
            "display_name": "Random Forest",
            "pipeline": Pipeline(
                steps=[
                    ("prep", build_numeric_preprocessor(feature_cols, scale=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__max_depth": [8, 12, None],
                "clf__min_samples_leaf": [2, 4, 8],
            },
        },
    }


def _select_and_fit_calibration(
    base_estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[CalibratedClassifierCV, str, dict[str, float]]:
    """Compare raw, sigmoid, and isotonic calibration strictly using CV Brier score on training data."""
    cv_brier: dict[str, float] = {}

    raw_scores = -cross_val_score(
        clone(base_estimator),
        X_train,
        y_train,
        cv=cv,
        scoring="neg_brier_score",
        n_jobs=-1,
    )
    cv_brier["uncalibrated"] = round(float(raw_scores.mean()), 6)

    best_method = "sigmoid"
    best_score = float("inf")
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(
            estimator=clone(base_estimator),
            method=method,
            cv=cv,
        )
        scores = -cross_val_score(
            cal,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_brier_score",
            n_jobs=-1,
        )
        mean_brier = float(scores.mean())
        cv_brier[method] = round(mean_brier, 6)
        if mean_brier < best_score:
            best_score = mean_brier
            best_method = method

    final_cal = CalibratedClassifierCV(
        estimator=clone(base_estimator),
        method=best_method,
        cv=cv,
    )
    final_cal.fit(X_train, y_train)
    return final_cal, best_method, cv_brier


def _export_tree_node(tree_obj, node_id: int, feature_names: list[str]) -> dict[str, Any]:
    """Recursively export a fitted scikit-learn DecisionTreeClassifier node to JSON."""
    left_id = int(tree_obj.children_left[node_id])
    right_id = int(tree_obj.children_right[node_id])
    if left_id == -1 and right_id == -1:
        values = tree_obj.value[node_id][0]
        total = float(values.sum())
        proba_placed = float(values[1] / total) if total > 0 else 0.0
        return {"leaf": True, "proba_placed": round(proba_placed, 6)}

    feat_idx = int(tree_obj.feature[node_id])
    return {
        "leaf": False,
        "feature": feature_names[feat_idx],
        "threshold": round(float(tree_obj.threshold[node_id]), 6),
        "left": _export_tree_node(tree_obj, left_id, feature_names),
        "right": _export_tree_node(tree_obj, right_id, feature_names),
    }


def _export_browser_artifacts(
    uncalibrated_models: dict[str, Pipeline],
    calibrated_models: dict[str, CalibratedClassifierCV],
    calibration_methods: dict[str, str],
    feature_cols: list[str],
) -> None:
    """Export exact browser-compatible parameters for Logistic Regression and Decision Tree.

    Random Forest (200 trees) is intentionally NOT approximated in JS; GitHub Pages
    clearly states that RF inference requires the FastAPI backend.
    """
    # 1. Decision Tree exact node export (uncalibrated tree probabilities, transparently labeled).
    dt_pipe = uncalibrated_models["decision_tree"]
    dt_prep = dt_pipe.named_steps["prep"].named_transformers_["num"]
    dt_medians = dt_prep.named_steps["imputer"].statistics_.tolist()
    dt_clf = dt_pipe.named_steps["clf"]
    tree_json = {
        "model_id": "decision_tree",
        "model_name": "Decision Tree (Browser Export)",
        "model_version": MODEL_VERSION,
        "calibration_status": f"uncalibrated raw leaf probabilities (FastAPI uses {calibration_methods['decision_tree']} calibration)",
        "features": feature_cols,
        "imputer_medians": [round(float(v), 6) for v in dt_medians],
        "tree": _export_tree_node(dt_clf.tree_, 0, feature_cols),
    }
    with BROWSER_TREE_PATH.open("w", encoding="utf-8") as f:
        json.dump(tree_json, f)

    # 2. Logistic Regression exact linear + scaler export.
    lr_pipe = uncalibrated_models["logistic_regression"]
    lr_num = lr_pipe.named_steps["prep"].named_transformers_["num"]
    lr_medians = lr_num.named_steps["imputer"].statistics_.tolist()
    lr_means = lr_num.named_steps["scaler"].mean_.tolist()
    lr_scales = lr_num.named_steps["scaler"].scale_.tolist()
    lr_clf = lr_pipe.named_steps["clf"]

    browser_bundle = {
        "model_version": MODEL_VERSION,
        "features": feature_cols,
        "models": {
            "logistic_regression": {
                "model_id": "logistic_regression",
                "display_name": "Logistic Regression",
                "calibration_status": f"browser export (uncalibrated; FastAPI uses {calibration_methods['logistic_regression']} calibration)",
                "imputer_medians": [round(float(v), 6) for v in lr_medians],
                "scaler_mean": [round(float(v), 6) for v in lr_means],
                "scaler_scale": [round(float(v), 6) for v in lr_scales],
                "coef": [round(float(v), 6) for v in lr_clf.coef_[0].tolist()],
                "intercept": round(float(lr_clf.intercept_[0]), 6),
            },
            "decision_tree": tree_json,
        },
        "backend_only_models": ["random_forest"],
    }
    with BROWSER_MODELS_PATH.open("w", encoding="utf-8") as f:
        json.dump(browser_bundle, f, indent=2)


def run_iq_ablation(
    df: pd.DataFrame,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compare model performance WITH vs WITHOUT the IQ feature (leakage/suitability audit)."""
    ablation: dict[str, Any] = {"models": {}}
    for label, feat_cols in (("with_iq", ENGINEERED_FEATURE_COLS), ("without_iq", ENGINEERED_FEATURE_COLS_NO_IQ)):
        X, y = prepare_training_data(df, feature_cols=feat_cols)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        specs = _build_base_specs(feat_cols)
        for model_id in ("logistic_regression", "random_forest"):
            pipe = specs[model_id]["pipeline"]
            if model_id == "random_forest":
                pipe.set_params(clf__max_depth=12, clf__min_samples_leaf=4)
            cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
            cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]
            ablation["models"].setdefault(model_id, {})[label] = {
                "num_features": len(feat_cols),
                "cv_f1_mean": round(float(cv_f1.mean()), 4),
                "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            }

    rf_with = ablation["models"]["random_forest"]["with_iq"]["cv_f1_mean"]
    rf_without = ablation["models"]["random_forest"]["without_iq"]["cv_f1_mean"]
    ablation["finding"] = (
        f"Removing IQ drops Random Forest 5-fold CV F1 from {rf_with:.4f} to {rf_without:.4f} "
        f"(delta = {rf_without - rf_with:+.4f}). In this synthetic dataset, IQ is part of the "
        "data-generation threshold rules, so retaining it is necessary to study the dataset accurately. "
        "However, IQ should NOT be assumed to measure real-world employability in institutional deployments."
    )
    with (REPORTS_DIR / "iq_ablation.json").open("w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2)
    return ablation


def train_and_evaluate(df: pd.DataFrame) -> dict[str, Any]:
    """Run full leak-free training, GridSearchCV, CV-based selection, calibration, evaluation & reporting."""
    ensure_directories()

    X, y = prepare_training_data(df, feature_cols=ENGINEERED_FEATURE_COLS)
    duplicate_features = int(X.duplicated().sum())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    specs = _build_base_specs(ENGINEERED_FEATURE_COLS)

    results: dict[str, Any] = {}
    results_by_id: dict[str, Any] = {}
    uncalibrated_models: dict[str, Pipeline] = {}
    calibrated_models: dict[str, CalibratedClassifierCV] = {}
    calibration_methods: dict[str, str] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cal_curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for model_id, spec in specs.items():
        display_name = spec["display_name"]
        grid = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_uncal = grid.best_estimator_
        uncalibrated_models[model_id] = best_uncal

        # Compute full 5-fold CV metrics for the tuned model strictly on training data.
        cv_acc = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_prec = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="precision", n_jobs=-1)
        cv_rec = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="recall", n_jobs=-1)
        cv_f1 = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_roc = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_pr = cross_val_score(best_uncal, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1)

        # Select & fit probability calibration strictly on training data via CV Brier score.
        cal_model, cal_method, cv_brier = _select_and_fit_calibration(best_uncal, X_train, y_train, cv)
        calibrated_models[model_id] = cal_model
        calibration_methods[model_id] = cal_method

        # Save each individual calibrated model artifact for genuine FastAPI model routing.
        artifact_path = MODELS_DIR / MODEL_REGISTRY[model_id]["artifact"]
        joblib.dump(cal_model, artifact_path)

        # Final untouched held-out test evaluation (never used for selection or tuning).
        y_proba_raw = best_uncal.predict_proba(X_test)[:, 1]
        y_proba_cal = cal_model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba_cal >= 0.5).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[display_name] = cm

        fpr, tpr, _ = roc_curve(y_test, y_proba_cal)
        roc_auc = float(roc_auc_score(y_test, y_proba_cal))
        roc_data[display_name] = (fpr, tpr, roc_auc)

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba_cal)
        pr_auc = float(average_precision_score(y_test, y_proba_cal))
        pr_data[display_name] = (rec_curve, prec_curve, pr_auc)

        frac_raw, mean_raw = calibration_curve(y_test, y_proba_raw, n_bins=10, strategy="uniform")
        frac_cal, mean_cal = calibration_curve(y_test, y_proba_cal, n_bins=10, strategy="uniform")
        cal_curves[display_name] = (mean_raw, frac_raw, mean_cal, frac_cal)

        entry = {
            "model_id": model_id,
            "display_name": display_name,
            "model_version": MODEL_VERSION,
            "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
            "calibration": {
                "method": cal_method,
                "cv_brier_scores": cv_brier,
                "test_brier_raw": round(float(brier_score_loss(y_test, y_proba_raw)), 6),
                "test_brier_calibrated": round(float(brier_score_loss(y_test, y_proba_cal)), 6),
            },
            "cv_5fold": {
                "accuracy_mean": round(float(cv_acc.mean()), 4),
                "precision_mean": round(float(cv_prec.mean()), 4),
                "recall_mean": round(float(cv_rec.mean()), 4),
                "f1_mean": round(float(cv_f1.mean()), 4),
                "f1_std": round(float(cv_f1.std()), 4),
                "roc_auc_mean": round(float(cv_roc.mean()), 4),
                "pr_auc_mean": round(float(cv_pr.mean()), 4),
            },
            "test_metrics": {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "brier_score": round(float(brier_score_loss(y_test, y_proba_cal)), 6),
            },
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                y_test, y_pred, target_names=["Not Placed", "Placed"], output_dict=True
            ),
        }
        results[display_name] = entry
        results_by_id[model_id] = entry

    # SELECT BEST MODEL STRICTLY BY 5-FOLD CV F1-SCORE (tie-break by CV ROC-AUC).
    # Held-out test metrics are NOT consulted here.
    best_model_id = max(
        results_by_id.keys(),
        key=lambda k: (results_by_id[k]["cv_5fold"]["f1_mean"], results_by_id[k]["cv_5fold"]["roc_auc_mean"]),
    )
    best_model_name = results_by_id[best_model_id]["display_name"]
    best_model = calibrated_models[best_model_id]

    joblib.dump(best_model, MODEL_PATH)

    # Random Forest impurity importance AND permutation importance (clearly distinguished!).
    rf_uncal = uncalibrated_models["random_forest"]
    rf_clf = rf_uncal.named_steps["clf"]
    impurity_importance = (
        pd.Series(rf_clf.feature_importances_, index=ENGINEERED_FEATURE_COLS)
        .sort_values(ascending=False)
        .round(4)
    )
    perm = permutation_importance(
        calibrated_models["random_forest"],
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="f1",
        n_jobs=-1,
    )
    perm_importance = (
        pd.Series(perm.importances_mean, index=ENGINEERED_FEATURE_COLS)
        .sort_values(ascending=False)
        .round(4)
    )

    # Run IQ ablation study.
    iq_ablation = run_iq_ablation(df, cv)

    # Export exact browser-compatible artifacts for Logistic Regression & Decision Tree.
    _export_browser_artifacts(uncalibrated_models, calibrated_models, calibration_methods, ENGINEERED_FEATURE_COLS)

    # Save metadata & registry.
    metadata = {
        "model_version": MODEL_VERSION,
        "best_model_id": best_model_id,
        "best_model_name": best_model_name,
        "selection_criterion": "5-fold Stratified CV F1-score on training split only (tie-break: CV ROC-AUC)",
        "calibration_method": calibration_methods[best_model_id],
        "feature_columns": ENGINEERED_FEATURE_COLS,
        "duplicate_feature_rows": duplicate_features,
        "cv_5fold": results_by_id[best_model_id]["cv_5fold"],
        "test_metrics": results_by_id[best_model_id]["test_metrics"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "synthetic_data_notice": (
            "Trained on synthetic student placement data for educational/experimental purposes only."
        ),
    }
    with MODEL_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    registry_payload = {
        "model_version": MODEL_VERSION,
        "best_model_id": best_model_id,
        "feature_columns": ENGINEERED_FEATURE_COLS,
        "models": {
            mid: {
                "model_id": mid,
                "display_name": MODEL_REGISTRY[mid]["display_name"],
                "artifact": MODEL_REGISTRY[mid]["artifact"],
                "calibration_method": calibration_methods[mid],
                "model_version": MODEL_VERSION,
                "cv_5fold": results_by_id[mid]["cv_5fold"],
                "test_metrics": results_by_id[mid]["test_metrics"],
            }
            for mid in MODEL_REGISTRY
        },
    }
    with MODELS_REGISTRY_PATH.open("w", encoding="utf-8") as f:
        json.dump(registry_payload, f, indent=2)

    comparison_payload = {
        "model_version": MODEL_VERSION,
        "selection_criterion": metadata["selection_criterion"],
        "best_model_id": best_model_id,
        "best_model": best_model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "duplicate_feature_rows": duplicate_features,
        "models": results,
        "random_forest_feature_importance": impurity_importance.to_dict(),
        "random_forest_permutation_importance": perm_importance.to_dict(),
        "iq_ablation_summary": iq_ablation["finding"],
    }

    # Save identically to outputs/metrics/, reports/, and docs/metrics/ (single source of truth!).
    for out_path in (
        METRICS_DIR / "model_comparison.json",
        REPORTS_DIR / "model_evaluation.json",
        DOCS_DIR / "metrics" / "model_comparison.json",
    ):
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(comparison_payload, f, indent=2)

    # Save CSV comparison table.
    csv_rows = []
    for name, info in results.items():
        csv_rows.append(
            {
                "model": name,
                "model_id": info["model_id"],
                "calibration": info["calibration"]["method"],
                "cv_f1_mean": info["cv_5fold"]["f1_mean"],
                "cv_f1_std": info["cv_5fold"]["f1_std"],
                "cv_roc_auc_mean": info["cv_5fold"]["roc_auc_mean"],
                "cv_pr_auc_mean": info["cv_5fold"]["pr_auc_mean"],
                "test_accuracy": info["test_metrics"]["accuracy"],
                "test_precision": info["test_metrics"]["precision"],
                "test_recall": info["test_metrics"]["recall"],
                "test_f1": info["test_metrics"]["f1_score"],
                "test_roc_auc": info["test_metrics"]["roc_auc"],
                "test_pr_auc": info["test_metrics"]["pr_auc"],
                "test_brier_raw": info["calibration"]["test_brier_raw"],
                "test_brier_calibrated": info["calibration"]["test_brier_calibrated"],
                "selected_by_cv": info["model_id"] == best_model_id,
            }
        )
    pd.DataFrame(csv_rows).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Generate evaluation plots in both outputs/figures/ and reports/.
    _plot_model_comparison(results)
    _plot_confusion_matrices(confusion_matrices)
    _plot_roc_curves(roc_data)
    _plot_pr_curves(pr_data)
    _plot_calibration_curves(cal_curves, results)
    _plot_feature_importance(impurity_importance, perm_importance)
    _write_markdown_report(comparison_payload, iq_ablation)

    return comparison_payload


def _plot_model_comparison(results: dict[str, Any]) -> None:
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    colors = ["#64748b", "#0ea5e9", "#0f766e"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    for i, ((name, info), color) in enumerate(zip(results.items(), colors)):
        vals = [info["test_metrics"][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Model Evaluation Comparison (Held-Out Test Set, Synthetic Data)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(confusion_matrices: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Not Placed", "Placed"], yticklabels=["Not Placed", "Placed"],
            ax=ax, annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices (Held-Out Test Set, Synthetic Data)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for dest in (FIGURES_DIR / "07_confusion_matrices.png", REPORTS_DIR / "confusion_matrix.png"):
        fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    colors = ["#64748b", "#0ea5e9", "#0f766e"]
    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, linewidth=2.3, color=color, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    ax.set_title("ROC Curves Comparison (Held-Out Test Set)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    for dest in (FIGURES_DIR / "08_roc_curves.png", REPORTS_DIR / "roc_curve.png"):
        fig.savefig(dest, dpi=150)
    plt.close(fig)


def _plot_pr_curves(pr_data: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    colors = ["#64748b", "#0ea5e9", "#0f766e"]
    for (name, (rec, prec, ap)), color in zip(pr_data.items(), colors):
        ax.plot(rec, prec, linewidth=2.3, color=color, label=f"{name} (PR-AUC = {ap:.4f})")
    ax.set_title("Precision-Recall Curves (Held-Out Test Set)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    for dest in (FIGURES_DIR / "10_precision_recall_curves.png", REPORTS_DIR / "precision_recall_curve.png"):
        fig.savefig(dest, dpi=150)
    plt.close(fig)


def _plot_calibration_curves(cal_curves: dict, results: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (name, (mean_raw, frac_raw, mean_cal, frac_cal)) in zip(axes, cal_curves.items()):
        cal_info = results[name]["calibration"]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Perfectly calibrated")
        ax.plot(mean_raw, frac_raw, marker="o", color="#d97706", label=f"Raw (Brier={cal_info['test_brier_raw']:.4f})")
        ax.plot(mean_cal, frac_cal, marker="s", color="#0f766e", label=f"{cal_info['method'].title()} (Brier={cal_info['test_brier_calibrated']:.4f})")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Observed Fraction Placed")
    fig.suptitle("Reliability Diagrams — Raw vs. Calibrated (Test Set)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for dest in (FIGURES_DIR / "11_calibration_curves.png", REPORTS_DIR / "calibration_curve.png"):
        fig.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(impurity: pd.Series, permutation: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    imp_ord = impurity.sort_values(ascending=True)
    axes[0].barh(imp_ord.index.str.replace("_", " "), imp_ord.values, color="#0284c7")
    axes[0].set_title("Random Forest Impurity Importance (MDI)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Mean Decrease in Impurity")

    perm_ord = permutation.sort_values(ascending=True)
    axes[1].barh(perm_ord.index.str.replace("_", " "), perm_ord.values, color="#0f766e")
    axes[1].set_title("Permutation Importance (Test F1 Drop)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Mean F1 Drop When Shuffled (10 repeats)")

    fig.suptitle("Feature Importance Comparison (Association, Not Causation)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(payload: dict[str, Any], iq_ablation: dict[str, Any]) -> None:
    lines = [
        "# PlacementIQ — Automated Model Evaluation Report",
        "",
        "> **Synthetic Data Notice:** All metrics below were generated on synthetic student placement data",
        "> (`college_student_placement_dataset.csv`). They do **not** represent real-world placement probabilities.",
        "",
        f"- **Model version:** `{payload['model_version']}`",
        f"- **Selection criterion:** {payload['selection_criterion']}",
        f"- **Selected best model (by CV F1):** **{payload['best_model']}** (`{payload['best_model_id']}`)",
        f"- **Train / Test split:** `{payload['train_size']}` / `{payload['test_size']}` (stratified, `random_state={RANDOM_STATE}`)",
        f"- **Duplicate engineered feature rows:** `{payload['duplicate_feature_rows']}`",
        "",
        "## Cross-Validation & Held-Out Test Metrics",
        "",
        "| Model | Calibration | Best Params | CV F1 (Mean ± Std) | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier (Cal) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in payload["models"].items():
        cv_m = info["cv_5fold"]
        te_m = info["test_metrics"]
        params = ", ".join(f"{k}={v}" for k, v in info["best_params"].items())
        lines.append(
            f"| {name} | {info['calibration']['method']} | `{params}` | "
            f"{cv_m['f1_mean']:.4f} ± {cv_m['f1_std']:.4f} | {cv_m['roc_auc_mean']:.4f} | "
            f"{te_m['accuracy']:.4f} | {te_m['precision']:.4f} | {te_m['recall']:.4f} | "
            f"{te_m['f1_score']:.4f} | {te_m['roc_auc']:.4f} | {te_m['pr_auc']:.4f} | {te_m['brier_score']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## IQ Feature Ablation Experiment",
            "",
            iq_ablation["finding"],
            "",
            "| Model | Variant | # Features | CV F1 | CV ROC-AUC | Test F1 | Test PR-AUC |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model_id, variants in iq_ablation["models"].items():
        for variant, vm in variants.items():
            lines.append(
                f"| `{model_id}` | `{variant}` | {vm['num_features']} | {vm['cv_f1_mean']:.4f} | "
                f"{vm['cv_roc_auc_mean']:.4f} | {vm['test_f1']:.4f} | {vm['test_pr_auc']:.4f} |"
            )

    with (REPORTS_DIR / "model_evaluation_report.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    summary = train_and_evaluate(cleaned_df)
    print(f"Selected best model (by 5-fold CV F1): {summary['best_model']}")
    for name, info in summary["models"].items():
        print(
            f"  - {name:20s} | CV F1={info['cv_5fold']['f1_mean']:.4f} | "
            f"Test F1={info['test_metrics']['f1_score']:.4f} | "
            f"PR-AUC={info['test_metrics']['pr_auc']:.4f} | "
            f"Brier={info['test_metrics']['brier_score']:.6f} ({info['calibration']['method']})"
        )
