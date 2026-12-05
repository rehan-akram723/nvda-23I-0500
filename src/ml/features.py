"""Strictly causal backward-looking feature engineering and leakage-safe target construction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MIN_LOOKBACK: int = 20

FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "intraday_ret",
    "hl_range",
    "close_pos",
    "vol_5d",
    "vol_20d",
    "ma_ratio_5_20",
    "price_to_sma20",
    "log_vol_ratio_20",
    "up_frac_20",
    "up_frac_60",
)


def build_features(bars: list[dict[str, Any]]) -> pd.DataFrame:
    """Build strictly causal features at each session t using only bars[0..t]."""
    if not bars:
        raise ValueError("Cannot build features from empty bars list.")

    df = pd.DataFrame(bars).copy()
    open_s = df["open"].astype(float)
    high_s = df["high"].astype(float)
    low_s = df["low"].astype(float)
    close_s = df["close"].astype(float)
    vol_s = df["volume"].astype(float)

    ret_1d = (close_s / close_s.shift(1)) - 1.0
    hl_diff = high_s - low_s
    close_pos = np.where(hl_diff > 0.0, (close_s - low_s) / hl_diff, 0.5)

    sma_5 = close_s.rolling(5, min_periods=5).mean()
    sma_20 = close_s.rolling(20, min_periods=20).mean()
    log_vol = np.log1p(vol_s)
    log_vol_ma20 = log_vol.rolling(20, min_periods=20).mean()

    up_1d = (close_s > close_s.shift(1)).astype(float)
    up_1d.iloc[0] = np.nan

    feat_df = pd.DataFrame(
        {
            "date": df["date"].astype(str),
            "close": close_s,
            "ret_1d": ret_1d,
            "ret_3d": (close_s / close_s.shift(3)) - 1.0,
            "ret_5d": (close_s / close_s.shift(5)) - 1.0,
            "ret_10d": (close_s / close_s.shift(10)) - 1.0,
            "ret_20d": (close_s / close_s.shift(20)) - 1.0,
            "intraday_ret": (close_s - open_s) / open_s,
            "hl_range": hl_diff / close_s,
            "close_pos": close_pos,
            "vol_5d": ret_1d.rolling(5, min_periods=5).std(ddof=0),
            "vol_20d": ret_1d.rolling(20, min_periods=20).std(ddof=0),
            "ma_ratio_5_20": (sma_5 / sma_20) - 1.0,
            "price_to_sma20": (close_s / sma_20) - 1.0,
            "log_vol_ratio_20": log_vol - log_vol_ma20,
            "up_frac_20": up_1d.rolling(20, min_periods=20).mean(),
            "up_frac_60": up_1d.rolling(60, min_periods=MIN_LOOKBACK).mean(),
        }
    )
    return feat_df


def build_supervised_dataset(
    bars: list[dict[str, Any]],
) -> tuple[pd.DataFrame, np.ndarray, list[str], str]:
    """Build supervised (X, y, feature_dates, trained_through) excluding the final unlabeled bar."""
    if len(bars) < MIN_LOOKBACK + 2:
        raise ValueError(
            f"Need at least {MIN_LOOKBACK + 2} bars for supervised training, got {len(bars)}."
        )

    feat_df = build_features(bars)
    closes = feat_df["close"].to_numpy(dtype=float)

    # Label t is 1 iff close[t+1] > close[t] (ties -> 0); final row has no next-day label.
    next_closes = np.roll(closes, -1)
    y_all = (next_closes[:-1] > closes[:-1]).astype(int)

    candidate_X = feat_df.iloc[:-1][list(FEATURE_COLUMNS)].copy()
    valid_mask = candidate_X.notna().all(axis=1) & np.isfinite(candidate_X).all(axis=1)

    valid_indices = np.flatnonzero(valid_mask.to_numpy())
    if len(valid_indices) == 0:
        raise ValueError("No valid supervised rows after lookback filtering.")

    X = candidate_X.iloc[valid_indices].reset_index(drop=True)
    y = y_all[valid_indices]
    feature_dates = feat_df.iloc[valid_indices]["date"].tolist()
    max_t = int(valid_indices[-1])
    # Label at max_t depends on close[max_t + 1], so trained_through is bars[max_t + 1]["date"].
    trained_through = str(bars[max_t + 1]["date"])
    return X, y, feature_dates, trained_through


def build_inference_row(bars: list[dict[str, Any]]) -> tuple[pd.DataFrame, str]:
    """Build single-row causal feature DataFrame for the latest bar bars[-1]."""
    if len(bars) < MIN_LOOKBACK + 1:
        raise ValueError(
            f"Need at least {MIN_LOOKBACK + 1} bars for inference, got {len(bars)}."
        )
    feat_df = build_features(bars)
    latest_X = feat_df.iloc[[-1]][list(FEATURE_COLUMNS)].reset_index(drop=True)
    if not latest_X.notna().all(axis=None) or not np.isfinite(latest_X.to_numpy()).all():
        raise ValueError(f"Latest bar {bars[-1].get('date')} produced non-finite features.")
    return latest_X, str(bars[-1]["date"])
