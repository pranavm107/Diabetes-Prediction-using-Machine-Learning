"""Data loading, validation, missing-value handling, and leak-free preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PATH,
    FEATURE_COLS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ZERO_INVALID_COLS,
)


class ZeroToNaNTransformer(BaseEstimator, TransformerMixin):
    """Replace biologically invalid zero values with NaN in specified columns."""

    def __init__(self, columns: Iterable[str] | None = None) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ZeroToNaNTransformer":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame | np.ndarray:
        cols = list(self.columns) if self.columns is not None else list(ZERO_INVALID_COLS)
        if isinstance(X, pd.DataFrame):
            X_copy = X.copy()
            for col in cols:
                if col in X_copy.columns:
                    X_copy[col] = X_copy[col].replace(0, np.nan)
            return X_copy

        X_arr = np.array(X, dtype=float, copy=True)
        return X_arr


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load and validate the PIMA Indians Diabetes dataset."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError(f"Dataset at {dataset_path} is empty.")

    expected_cols = set(FEATURE_COLS + [TARGET_COL])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    return df


def summarize_data_quality(df: pd.DataFrame) -> dict[str, object]:
    """Return counts of missing values, invalid zeros, and class distribution."""
    invalid_zeros = {
        col: int((df[col] == 0).sum())
        for col in ZERO_INVALID_COLS
        if col in df.columns
    }
    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    class_counts = {int(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}

    return {
        "n_rows": int(df.shape[0]),
        "n_features": len(FEATURE_COLS),
        "invalid_zeros": invalid_zeros,
        "missing_values": missing_values,
        "class_counts": class_counts,
    }


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input feature matrix X and target vector y."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def build_preprocessing_pipeline(imputation_strategy: str = "median") -> Pipeline:
    """Build a leak-free scikit-learn preprocessing pipeline.

    Steps:
        1. Replace invalid zeros with NaN in clinical measurement columns.
        2. Impute missing values (default: median, robust to skewed distributions).
        3. Standardize features to zero mean and unit variance.
    """
    valid_strategies = {"mean", "median", "most_frequent"}
    if imputation_strategy not in valid_strategies:
        raise ValueError(
            f"Unsupported imputation_strategy='{imputation_strategy}'. "
            f"Expected one of {sorted(valid_strategies)}."
        )

    return Pipeline(
        steps=[
            ("zero_to_nan", ZeroToNaNTransformer(columns=ZERO_INVALID_COLS)),
            ("imputer", SimpleImputer(strategy=imputation_strategy)),
            ("scaler", StandardScaler()),
        ]
    )


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train-test split preserving class proportions."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def preprocess_for_unsupervised(
    X: pd.DataFrame,
    imputation_strategy: str = "median",
) -> tuple[np.ndarray, Pipeline]:
    """Fit and transform input features only for unsupervised learning and PCA."""
    pipeline = build_preprocessing_pipeline(imputation_strategy=imputation_strategy)
    X_scaled = pipeline.fit_transform(X)
    return X_scaled, pipeline

