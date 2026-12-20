"""Leak-free scikit-learn preprocessing pipelines."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_numeric_preprocessor(
    feature_cols: list[str],
    scale: bool = False,
) -> ColumnTransformer:
    """Build a ColumnTransformer fitted exclusively inside training folds.

    Always applies median imputation (so missing inference values are handled
    cleanly without leakage) and optionally StandardScaler for linear models.
    """
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[("num", Pipeline(steps=steps), list(feature_cols))],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_raw_mixed_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale: bool = True,
) -> ColumnTransformer:
    """Build a mixed numeric + categorical preprocessor using OneHotEncoder(handle_unknown='ignore')."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(numeric_cols)),
            ("cat", cat_pipeline, list(categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
