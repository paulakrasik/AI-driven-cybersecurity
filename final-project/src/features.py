"""Deterministic feature validation and train-only scaling utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLUMNS


class LeakageSafePreprocessor:
    """Validates feature schema and applies StandardScaler fit strictly on training data."""

    def __init__(self, feature_columns: list[str] | None = None) -> None:
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.scaler = StandardScaler()
        self._is_fitted = False

    def validate(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        values = df[self.feature_columns].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Input features contain NaN or infinite values.")

    def fit(self, train_df: pd.DataFrame) -> "LeakageSafePreprocessor":
        self.validate(train_df)
        self.scaler.fit(train_df[self.feature_columns].to_numpy(dtype=float))
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("LeakageSafePreprocessor must be fit on training data first.")
        self.validate(df)
        return self.scaler.transform(df[self.feature_columns].to_numpy(dtype=float))

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)


def extract_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return validated feature frame and binary integer label vector."""
    if "label" not in df.columns:
        raise ValueError("DataFrame must include a 'label' column.")
    y = df["label"].to_numpy(dtype=int)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be binary (0=human, 1=bot).")
    return df[FEATURE_COLUMNS].copy(), y
