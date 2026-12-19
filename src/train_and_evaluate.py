"""Steps 5 & 6: Model training, cross-validation, evaluation, and visual comparison."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CLEANED_DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directories,
)
from src.feature_engineering import ENGINEERED_FEATURE_COLS, prepare_training_data

sns.set_theme(style="whitegrid")


def build_models() -> dict[str, Pipeline]:
    """Return the three classification pipelines requested by the workflow."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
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
        "Decision Tree": Pipeline(
            steps=[
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=15,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(df: pd.DataFrame) -> dict[str, Any]:
    """Train, cross-validate, evaluate, plot, and save the best placement classifier."""
    ensure_directories()

    X, y = prepare_training_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results: dict[str, Any] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        # 5-fold stratified cross-validation on training set.
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=("accuracy", "precision", "recall", "f1", "roc_auc"),
            n_jobs=-1,
        )

        # Fit on full training split and evaluate on untouched test split.
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[name] = cm

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = float(roc_auc_score(y_test, y_proba))
        roc_data[name] = (fpr, tpr, roc_auc)

        results[name] = {
            "cv_5fold": {
                "accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
                "f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
                "f1_std": round(float(cv_scores["test_f1"].std()), 4),
                "roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            },
            "test_metrics": {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4),
            },
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                y_test, y_pred, target_names=["Not Placed", "Placed"], output_dict=True
            ),
        }

    # Select best model by test F1-score (tie-break by ROC-AUC).
    best_model_name = max(
        results.keys(),
        key=lambda k: (results[k]["test_metrics"]["f1_score"], results[k]["test_metrics"]["roc_auc"]),
    )
    best_model = fitted_models[best_model_name]

    # Save best model & metadata for FastAPI deployment.
    joblib.dump(best_model, MODEL_PATH)

    rf_clf = fitted_models["Random Forest"].named_steps["clf"]
    feature_importance = (
        pd.Series(rf_clf.feature_importances_, index=ENGINEERED_FEATURE_COLS)
        .sort_values(ascending=False)
        .round(4)
    )

    metadata = {
        "best_model_name": best_model_name,
        "feature_columns": ENGINEERED_FEATURE_COLS,
        "test_metrics": results[best_model_name]["test_metrics"],
        "cv_5fold": results[best_model_name]["cv_5fold"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "random_state": RANDOM_STATE,
    }
    with MODEL_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    comparison_payload = {
        "best_model": best_model_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": results,
        "random_forest_feature_importance": feature_importance.to_dict(),
    }
    with (METRICS_DIR / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    # --- Visualizations ---
    _plot_model_comparison(results)
    _plot_confusion_matrices(confusion_matrices)
    _plot_roc_curves(roc_data)
    _plot_feature_importance(feature_importance)

    return comparison_payload


def _plot_model_comparison(results: dict[str, Any]) -> None:
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_names = list(results.keys())
    colors = ["#64748b", "#0ea5e9", "#2563eb"]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (name, color) in enumerate(zip(model_names, colors)):
        vals = [results[name]["test_metrics"][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Model Evaluation Comparison (Held-Out Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(confusion_matrices: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Not Placed", "Placed"],
            yticklabels=["Not Placed", "Placed"],
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices (Test Set)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    colors = ["#64748b", "#0ea5e9", "#2563eb"]
    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, linewidth=2.3, color=color, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    ax.set_title("ROC Curves Comparison (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_roc_curves.png", dpi=150)
    plt.close(fig)


def _plot_feature_importance(feature_importance: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ordered = feature_importance.sort_values(ascending=True)
    colors = ["#2563eb" if i >= len(ordered) - 5 else "#93c5fd" for i in range(len(ordered))]
    ax.barh(ordered.index.str.replace("_", " "), ordered.values, color=colors)
    for idx, val in enumerate(ordered.values):
        ax.text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=9)
    ax.set_title("Random Forest Feature Importance (Top 5 Highlighted)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Decrease in Impurity")
    ax.set_xlim(0, ordered.max() * 1.16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_feature_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    summary = train_and_evaluate(cleaned_df)
    print(f"Best model: {summary['best_model']}")
    for model_name, metrics in summary["models"].items():
        print(model_name, metrics["test_metrics"])
