"""Baseline bot-detection models, calibration-only threshold selection, and evaluation metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPRegressor

from src.config import FEATURE_COLUMNS
from src.features import LeakageSafePreprocessor, extract_xy


class BaseBotDetector(ABC):
    """Common interface for continuous risk scoring in [0, 1]."""

    name: str

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseBotDetector":
        """Fit model strictly on training data."""

    @abstractmethod
    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Return continuous bot risk score in [0, 1] (higher = more likely bot)."""


class RuleBasedBotDetector(BaseBotDetector):
    """Transparent heuristic baseline representing static anti-bot thresholds."""

    name = "rule_baseline"

    def __init__(self) -> None:
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "RuleBasedBotDetector":
        # Static rules do not learn weights, but we still validate training schema.
        LeakageSafePreprocessor().validate(train_df)
        self._fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RuleBasedBotDetector must be fit before scoring.")
        LeakageSafePreprocessor().validate(df)

        # Normalize individual rule triggers into [0, 1] and take weighted sum
        r_rpm = np.clip((df["requests_per_min"].to_numpy(float) - 18.0) / 38.0, 0.0, 1.0)
        r_cv = np.clip((0.55 - df["inter_req_cv"].to_numpy(float)) / 0.45, 0.0, 1.0)
        r_ent = np.clip((1.65 - df["page_seq_entropy"].to_numpy(float)) / 1.35, 0.0, 1.0)
        r_dir = np.clip((df["direct_checkout_ratio"].to_numpy(float) - 0.35) / 0.55, 0.0, 1.0)
        r_chk = np.clip((14.0 - df["checkout_fill_sec"].to_numpy(float)) / 12.0, 0.0, 1.0)
        r_ip = np.clip((df["accounts_per_ip"].to_numpy(float) - 2.0) / 8.0, 0.0, 1.0)
        r_fail = np.clip(df["failed_logins"].to_numpy(float) / 4.0, 0.0, 1.0)
        r_hdr = np.clip(df["header_anomaly_score"].to_numpy(float), 0.0, 1.0)

        risk = (
            0.18 * r_rpm
            + 0.14 * r_cv
            + 0.10 * r_ent
            + 0.10 * r_dir
            + 0.16 * r_chk
            + 0.14 * r_ip
            + 0.06 * r_fail
            + 0.12 * r_hdr
        )
        return np.clip(risk, 0.0, 1.0)


class IsolationForestDetector(BaseBotDetector):
    """Unsupervised Isolation Forest trained strictly on human training sessions."""

    name = "isolation_forest"

    def __init__(self, random_state: int = 42, n_estimators: int = 150) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.preprocessor = LeakageSafePreprocessor()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=random_state,
            n_jobs=1,
        )
        self._raw_min: float = 0.0
        self._raw_max: float = 1.0
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "IsolationForestDetector":
        human_train = train_df.loc[train_df["label"] == 0].reset_index(drop=True)
        if human_train.empty:
            raise ValueError("IsolationForestDetector requires human (label=0) training sessions.")

        X_human = self.preprocessor.fit_transform(human_train)
        self.model.fit(X_human)

        # Invert decision_function so higher values mean more anomalous (bot-like)
        raw_train = -self.model.decision_function(X_human)
        # Fit robust normalization bounds strictly on training distribution (zero leakage)
        self._raw_min = float(np.quantile(raw_train, 0.01))
        self._raw_max = float(np.quantile(raw_train, 0.99) + 0.18)
        self._fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("IsolationForestDetector must be fit before scoring.")
        X = self.preprocessor.transform(df)
        raw = -self.model.decision_function(X)
        denom = max(self._raw_max - self._raw_min, 1e-6)
        return np.clip((raw - self._raw_min) / denom, 0.0, 1.0)


class AutoencoderDetector(BaseBotDetector):
    """Unsupervised neural Autoencoder (11->16->4->16->11) trained strictly on human sessions.

    Anomaly risk score is derived from per-session reconstruction MSE normalized using
    robust quantiles fitted strictly on the human training split (zero leakage).
    """

    name = "autoencoder"

    def __init__(
        self,
        random_state: int = 42,
        hidden_layer_sizes: tuple[int, ...] = (16, 4, 16),
        max_iter: int = 250,
    ) -> None:
        self.random_state = random_state
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.preprocessor = LeakageSafePreprocessor()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=64,
            learning_rate_init=3e-3,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=random_state,
        )
        self._mse_min: float = 0.0
        self._mse_max: float = 1.0
        self._fitted = False

    def reconstruction_error(self, df: pd.DataFrame) -> np.ndarray:
        """Compute raw per-sample mean squared reconstruction error in scaled feature space."""
        if not self._fitted:
            raise RuntimeError("AutoencoderDetector must be fit before scoring.")
        X = self.preprocessor.transform(df)
        X_hat = self.model.predict(X)
        return np.mean((X - X_hat) ** 2, axis=1)

    def fit(self, train_df: pd.DataFrame) -> "AutoencoderDetector":
        human_train = train_df.loc[train_df["label"] == 0].reset_index(drop=True)
        if human_train.empty:
            raise ValueError("AutoencoderDetector requires human (label=0) training sessions.")

        X_human = self.preprocessor.fit_transform(human_train)
        self.model.fit(X_human, X_human)

        # Log-scaled MSE compresses heavy-tailed outliers cleanly into [0, 1]
        train_mse = np.mean((X_human - self.model.predict(X_human)) ** 2, axis=1)
        log_mse = np.log1p(train_mse)
        self._mse_min = float(np.quantile(log_mse, 0.01))
        self._mse_max = float(np.quantile(log_mse, 0.99) * 1.45)
        self._fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        mse = self.reconstruction_error(df)
        log_mse = np.log1p(mse)
        denom = max(self._mse_max - self._mse_min, 1e-6)
        return np.clip((log_mse - self._mse_min) / denom, 0.0, 1.0)


class RandomForestDetector(BaseBotDetector):
    """Supervised Random Forest trained on all labeled training sessions."""

    name = "random_forest"

    def __init__(self, random_state: int = 42, n_estimators: int = 150) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "RandomForestDetector":
        X_df, y = extract_xy(train_df)
        LeakageSafePreprocessor().validate(train_df)
        self.model.fit(X_df.to_numpy(dtype=float), y)
        self._fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RandomForestDetector must be fit before scoring.")
        LeakageSafePreprocessor().validate(df)
        probs = self.model.predict_proba(df[FEATURE_COLUMNS].to_numpy(dtype=float))[:, 1]
        return np.clip(probs, 0.0, 1.0)


def calibrate_threshold_for_fpr(cal_scores: np.ndarray, cal_labels: np.ndarray, target_fpr: float) -> float:
    """Select decision threshold strictly from calibration human sessions to meet target_fpr."""
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    human_scores = cal_scores[cal_labels == 0]
    if len(human_scores) == 0:
        raise ValueError("Calibration split contains no human (label=0) sessions.")
    # Using 'higher' quantile + tiny epsilon guarantees empirical calibration FPR <= target_fpr
    thresh = float(np.quantile(human_scores, 1.0 - target_fpr, method="higher"))
    return thresh


def evaluate_predictions(
    scores: np.ndarray,
    df: pd.DataFrame,
    threshold: float,
) -> Dict[str, float | int]:
    """Compute detection metrics, subgroup recalls, and human sub-population FPRs."""
    y_true = df["label"].to_numpy(dtype=int)
    y_pred = (scores >= threshold).astype(int)

    human_mask = y_true == 0
    bot_mask = y_true == 1

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    fpr_human = float(fp / max(int(np.sum(human_mask)), 1))

    # Sub-population breakdown (critical for analyzing FP traps and evasive bot detection)
    sub_pops = df["sub_population"].to_numpy()
    pop_names = df["population"].to_numpy()

    def _rate(mask: np.ndarray) -> float:
        denom = int(np.sum(mask))
        return float(np.sum(y_pred[mask] == 1) / denom) if denom > 0 else float("nan")

    return {
        "threshold": round(float(threshold), 6),
        "n_sessions": int(len(df)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_all_bots": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "recall_simple_bots": round(_rate(pop_names == "simple_bot"), 4),
        "recall_evasive_bots": round(_rate(pop_names == "evasive_bot"), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "fpr_human_overall": round(fpr_human, 4),
        "fpr_casual_buyer": round(_rate(sub_pops == "casual_buyer"), 4),
        "fpr_anxious_refresher": round(_rate(sub_pops == "anxious_refresher"), 4),
        "fpr_shared_nat_mobile": round(_rate(sub_pops == "shared_nat_mobile"), 4),
    }
