"""
Machine Learning pipeline for TradingWithOm AI.

Predicts whether the next trading day's closing price will be HIGHER than
the current closing price (binary classification: 1 = Up, 0 = Down/Flat).

Key Anti-Leakage Principles:
  - Uses strictly completed historical candles.
  - All features at row `t` depend ONLY on data up to and including `t`.
  - Target at row `t` is: Close[t+1] > Close[t].
  - Latest row (where Close[t+1] is unknown) is kept SEPARATE for inference.
  - Chronological train/test split (no random shuffling of time series).
  - Expanding-window walk-forward validation (TimeSeriesSplit).
  - Compared against a simple majority-class baseline.
  - Fixed random seed for reproducibility.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_SEED
from utils.indicators import compute_ema, compute_macd, compute_rsi


FEATURE_COLUMNS = [
    "ret_1d",
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ma_ratio_9_21",
    "ma_ratio_21_50",
    "price_to_ema21",
    "rsi_14",
    "macd_norm",
    "macd_hist_norm",
    "volatility_10d",
    "volatility_20d",
    "vol_change_1d",
    "vol_ratio_10d",
    "momentum_5d",
    "momentum_10d",
    "hl_range_pct",
]

FEATURE_LABELS = {
    "ret_1d": "1D Return",
    "ret_lag_1": "Return Lag 1",
    "ret_lag_2": "Return Lag 2",
    "ret_lag_3": "Return Lag 3",
    "ret_lag_5": "Return Lag 5",
    "ma_ratio_9_21": "EMA 9 / EMA 21 Ratio",
    "ma_ratio_21_50": "EMA 21 / EMA 50 Ratio",
    "price_to_ema21": "Close / EMA 21 Ratio",
    "rsi_14": "RSI (14)",
    "macd_norm": "MACD / Price",
    "macd_hist_norm": "MACD Hist / Price",
    "volatility_10d": "10D Volatility",
    "volatility_20d": "20D Volatility",
    "vol_change_1d": "Volume % Change",
    "vol_ratio_10d": "Volume / 10D Avg",
    "momentum_5d": "5D Momentum",
    "momentum_10d": "10D Momentum",
    "hl_range_pct": "High-Low Range %",
}


def build_feature_matrix(ohlcv_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Build lag-safe features and next-day direction target from OHLCV data.

    Returns:
      - X_labeled: features for rows with a known next-day close
      - y_labeled: binary target (1 if next close > current close else 0)
      - latest_row: most recent completed candle features reserved strictly for inference
    """
    df = ohlcv_df.copy().sort_index()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float).replace(0.0, np.nan)

    feat = pd.DataFrame(index=df.index)
    ret = close.pct_change()
    feat["ret_1d"] = ret
    feat["ret_lag_1"] = ret.shift(1)
    feat["ret_lag_2"] = ret.shift(2)
    feat["ret_lag_3"] = ret.shift(3)
    feat["ret_lag_5"] = ret.shift(5)

    ema9 = compute_ema(close, 9)
    ema21 = compute_ema(close, 21)
    ema50 = compute_ema(close, 50)
    feat["ma_ratio_9_21"] = (ema9 / ema21) - 1.0
    feat["ma_ratio_21_50"] = (ema21 / ema50) - 1.0
    feat["price_to_ema21"] = (close / ema21) - 1.0

    feat["rsi_14"] = compute_rsi(close, 14)

    macd_line, _, macd_hist = compute_macd(close, 12, 26, 9)
    feat["macd_norm"] = macd_line / close
    feat["macd_hist_norm"] = macd_hist / close

    feat["volatility_10d"] = ret.rolling(10).std()
    feat["volatility_20d"] = ret.rolling(20).std()

    vol_filled = volume.ffill().fillna(1.0)
    feat["vol_change_1d"] = vol_filled.pct_change().clip(-5.0, 5.0)
    feat["vol_ratio_10d"] = (vol_filled / vol_filled.rolling(10).mean()).clip(0.0, 10.0)

    feat["momentum_5d"] = (close / close.shift(5)) - 1.0
    feat["momentum_10d"] = (close / close.shift(10)) - 1.0
    feat["hl_range_pct"] = (high - low) / close

    # Replace infinities and drop warm-up rows where indicators are NaN
    feat = feat.replace([np.inf, -np.inf], np.nan).dropna()

    # Keep the latest completed observation separate for live/next-day inference
    if len(feat) < 60:
        return pd.DataFrame(), pd.Series(dtype=int), pd.DataFrame()

    latest_row = feat.iloc[[-1]].copy()
    next_close = close.shift(-1).reindex(feat.index)
    target = (next_close > close.reindex(feat.index)).astype(int)

    # Exclude any row whose next-day close does not yet exist (including the latest candle)
    valid_mask = next_close.notna()
    X_labeled = feat.loc[valid_mask, FEATURE_COLUMNS].copy()
    y_labeled = target.loc[valid_mask].copy()

    return X_labeled, y_labeled, latest_row[FEATURE_COLUMNS]


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "confusion_matrix": cm.tolist(),
    }


def _walk_forward_accuracy(model_factory, X: pd.DataFrame, y: pd.Series, n_splits: int = 4) -> float:
    """Expanding-window chronological cross-validation accuracy."""
    if len(X) < 100:
        n_splits = 3
    if len(X) < 70:
        return 0.0
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores: List[float] = []
    for tr_idx, te_idx in tscv.split(X):
        if y.iloc[tr_idx].nunique() < 2:
            continue
        model = model_factory()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        preds = model.predict(X.iloc[te_idx])
        scores.append(accuracy_score(y.iloc[te_idx], preds) * 100.0)
    return round(float(np.mean(scores)), 2) if scores else 0.0


def train_and_evaluate_models(
    ohlcv_df: pd.DataFrame,
    test_ratio: float = 0.25,
    rf_estimators: int = 200,
    rf_max_depth: int = 5,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """
    Train Random Forest and Logistic Regression classifiers chronologically,
    compare against a majority-class baseline, run walk-forward validation,
    and estimate next-day upward/downward probability on the latest candle.
    """
    if ohlcv_df is None or len(ohlcv_df) < 120:
        return {
            "ok": False,
            "error": (
                "Insufficient historical data for reliable ML training. "
                "Please select at least 1 Year of daily data (minimum ~120 candles)."
            ),
        }

    X, y, latest_row = build_feature_matrix(ohlcv_df)
    if X.empty or len(X) < 60:
        return {
            "ok": False,
            "error": "Not enough valid rows remain after indicator warm-up and cleaning.",
        }

    split_idx = int(len(X) * (1.0 - test_ratio))
    split_idx = max(30, min(len(X) - 15, split_idx))

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    if y_train.nunique() < 2:
        return {
            "ok": False,
            "error": "Training slice contains only one class; select a longer historical period.",
        }

    def make_rf():
        return RandomForestClassifier(
            n_estimators=int(rf_estimators),
            max_depth=int(rf_max_depth),
            min_samples_leaf=5,
            random_state=random_seed,
            n_jobs=1,
        )

    def make_lr():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_seed)),
        ])

    # Fit on chronological training period
    rf_model = make_rf()
    lr_model = make_lr()
    rf_model.fit(X_train, y_train)
    lr_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)
    lr_pred = lr_model.predict(X_test)

    # Simple baseline: always predict the majority class observed in training data
    majority_class = int(y_train.mean() >= 0.5)
    baseline_pred = np.full(shape=len(y_test), fill_value=majority_class, dtype=int)

    rf_metrics = _evaluate_predictions(y_test.values, rf_pred)
    lr_metrics = _evaluate_predictions(y_test.values, lr_pred)
    baseline_metrics = _evaluate_predictions(y_test.values, baseline_pred)

    rf_metrics["wf_accuracy"] = _walk_forward_accuracy(make_rf, X, y)
    lr_metrics["wf_accuracy"] = _walk_forward_accuracy(make_lr, X, y)
    baseline_metrics["wf_accuracy"] = baseline_metrics["accuracy"]

    # Feature importance from Random Forest (mean decrease in impurity)
    rf_importance = (
        pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "label": [FEATURE_LABELS[f] for f in FEATURE_COLUMNS],
            "importance": rf_model.feature_importances_,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Logistic Regression standardized coefficient magnitudes
    lr_coefs = lr_model.named_steps["clf"].coef_[0]
    lr_importance = (
        pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "label": [FEATURE_LABELS[f] for f in FEATURE_COLUMNS],
            "coefficient": lr_coefs,
            "abs_coefficient": np.abs(lr_coefs),
        })
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )

    # Next-day probability estimate using the latest completed candle (never in X_train/X_test)
    rf_prob = rf_model.predict_proba(latest_row)[0]
    lr_prob = lr_model.predict_proba(latest_row)[0]

    rf_classes = list(rf_model.classes_)
    lr_classes = list(lr_model.classes_)

    rf_up_prob = float(rf_prob[rf_classes.index(1)]) * 100.0 if 1 in rf_classes else 0.0
    lr_up_prob = float(lr_prob[lr_classes.index(1)]) * 100.0 if 1 in lr_classes else 0.0

    # Refit on all labeled completed candles ONLY for forward inference?
    # Better for academic transparency: keep evaluation-consistent models above AND clearly label date.
    return {
        "ok": True,
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "total_samples": int(len(X)),
        "train_start": X_train.index.min().strftime("%Y-%m-%d"),
        "train_end": X_train.index.max().strftime("%Y-%m-%d"),
        "test_start": X_test.index.min().strftime("%Y-%m-%d"),
        "test_end": X_test.index.max().strftime("%Y-%m-%d"),
        "inference_date": latest_row.index.max().strftime("%Y-%m-%d"),
        "up_class_ratio_train": round(float(y_train.mean()) * 100.0, 2),
        "up_class_ratio_test": round(float(y_test.mean()) * 100.0, 2),
        "baseline_label": "Always Up" if majority_class == 1 else "Always Down",
        "models": {
            "Random Forest": {
                **rf_metrics,
                "prob_up": round(rf_up_prob, 2),
                "prob_down": round(100.0 - rf_up_prob, 2),
            },
            "Logistic Regression": {
                **lr_metrics,
                "prob_up": round(lr_up_prob, 2),
                "prob_down": round(100.0 - lr_up_prob, 2),
            },
            "Baseline (Majority)": {
                **baseline_metrics,
                "prob_up": 100.0 if majority_class == 1 else 0.0,
                "prob_down": 0.0 if majority_class == 1 else 100.0,
            },
        },
        "rf_importance": rf_importance,
        "lr_importance": lr_importance,
        "test_dates": X_test.index.strftime("%Y-%m-%d").tolist(),
        "test_actual": y_test.values.tolist(),
        "rf_test_pred": rf_pred.tolist(),
        "lr_test_pred": lr_pred.tolist(),
    }
