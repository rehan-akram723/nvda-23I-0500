"""Statistical data-distribution drift and matured-outcome bias detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

# Frozen drift and bias policy constants (not overridable at runtime during replay)
DRIFT_RECENT_WINDOW: int = 20
DRIFT_MIN_REFERENCE_ROWS: int = 40
DRIFT_MAX_REFERENCE_ROWS: int = 250
KS_STAT_THRESHOLD: float = 0.35
KS_PVALUE_THRESHOLD: float = 0.01
VOLATILITY_RATIO_HIGH: float = 2.0
VOLATILITY_RATIO_LOW: float = 0.4
VOLUME_RATIO_HIGH: float = 2.2
VOLUME_RATIO_LOW: float = 0.4
MIN_MATURED_FOR_BIAS: int = 10
BIAS_ABS_DIFF_THRESHOLD: float = 0.20
MATURED_BRIER_THRESHOLD: float = 0.30


@dataclass(frozen=True)
class DriftReport:
    """Result of evaluating statistical distribution drift and matured prediction bias."""

    drift_detected: bool
    reasons: list[str]
    statistic: float
    threshold: float
    window: int
    details: dict[str, Any]


def detect_drift(
    valid_bars: list[dict[str, Any]],
    matured_outcomes: list[dict[str, Any]] | None = None,
) -> DriftReport:
    """Detect statistical drift on clean validated bars and systematic bias on matured outcomes."""
    reasons: list[str] = []
    max_ks_stat = 0.0
    details: dict[str, Any] = {
        "n_valid_bars": len(valid_bars),
        "recent_window": DRIFT_RECENT_WINDOW,
        "ks_threshold": KS_STAT_THRESHOLD,
        "ks_pvalue_threshold": KS_PVALUE_THRESHOLD,
    }

    if len(valid_bars) >= DRIFT_RECENT_WINDOW + DRIFT_MIN_REFERENCE_ROWS:
        recent = valid_bars[-DRIFT_RECENT_WINDOW:]
        ref_slice = valid_bars[:-DRIFT_RECENT_WINDOW]
        if len(ref_slice) > DRIFT_MAX_REFERENCE_ROWS:
            ref_slice = ref_slice[-DRIFT_MAX_REFERENCE_ROWS:]

        def _series(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
            closes = np.array([float(r["close"]) for r in rows], dtype=float)
            highs = np.array([float(r["high"]) for r in rows], dtype=float)
            lows = np.array([float(r["low"]) for r in rows], dtype=float)
            vols = np.array([float(r["volume"]) for r in rows], dtype=float)
            rets = np.diff(closes) / closes[:-1]
            hl_range = (highs - lows) / closes
            log_vol = np.log1p(vols)
            return {
                "ret_1d": rets,
                "hl_range": hl_range,
                "log_volume": log_vol,
                "volume": vols,
            }

        ref_s = _series(ref_slice)
        rec_s = _series(recent)
        ks_results: dict[str, dict[str, float]] = {}

        for feat in ("ret_1d", "hl_range", "log_volume"):
            stat, pval = ks_2samp(ref_s[feat], rec_s[feat])
            stat_f = float(stat)
            pval_f = float(pval)
            ks_results[feat] = {"statistic": stat_f, "pvalue": pval_f}
            if stat_f > max_ks_stat:
                max_ks_stat = stat_f
            if stat_f >= KS_STAT_THRESHOLD and pval_f < KS_PVALUE_THRESHOLD:
                reasons.append(f"ks_{feat}(stat={stat_f:.3f},p={pval_f:.4g})")

        ref_std = float(np.std(ref_s["ret_1d"]))
        rec_std = float(np.std(rec_s["ret_1d"]))
        vol_ratio = (rec_std / ref_std) if ref_std > 1e-12 else 1.0
        if vol_ratio >= VOLATILITY_RATIO_HIGH or vol_ratio <= VOLATILITY_RATIO_LOW:
            reasons.append(f"volatility_shift(ratio={vol_ratio:.3f})")

        ref_vol_mean = float(np.mean(ref_s["volume"]))
        rec_vol_mean = float(np.mean(rec_s["volume"]))
        volume_ratio = (rec_vol_mean / ref_vol_mean) if ref_vol_mean > 0.0 else 1.0
        if volume_ratio >= VOLUME_RATIO_HIGH or volume_ratio <= VOLUME_RATIO_LOW:
            reasons.append(f"volume_shift(ratio={volume_ratio:.3f})")

        details.update(
            {
                "n_reference_bars": len(ref_slice),
                "ks": ks_results,
                "volatility_ratio": vol_ratio,
                "volume_ratio": volume_ratio,
            }
        )
    else:
        details["data_drift_skipped"] = "insufficient_reference_bars"

    # Systematic prediction bias & realized Brier degradation on matured outcomes
    matured = matured_outcomes or []
    details["n_matured_outcomes"] = len(matured)
    bias_stat = 0.0
    if len(matured) >= MIN_MATURED_FOR_BIAS:
        recent_matured = matured[-30:]
        probs = np.array([float(m["prob_up"]) for m in recent_matured], dtype=float)
        actuals = np.array([float(m["actual_up"]) for m in recent_matured], dtype=float)
        mean_prob = float(np.mean(probs))
        mean_actual = float(np.mean(actuals))
        bias_diff = abs(mean_prob - mean_actual)
        brier = float(np.mean((probs - actuals) ** 2))
        bias_stat = bias_diff
        details.update(
            {
                "matured_mean_prob": mean_prob,
                "matured_mean_actual": mean_actual,
                "matured_bias_abs_diff": bias_diff,
                "matured_brier": brier,
            }
        )
        if bias_diff >= BIAS_ABS_DIFF_THRESHOLD:
            reasons.append(f"prediction_bias(abs_diff={bias_diff:.3f})")
        if brier >= MATURED_BRIER_THRESHOLD:
            reasons.append(f"matured_brier_degraded(brier={brier:.3f})")

    primary_stat = max(max_ks_stat, bias_stat)
    return DriftReport(
        drift_detected=len(reasons) > 0,
        reasons=reasons,
        statistic=float(primary_stat),
        threshold=KS_STAT_THRESHOLD,
        window=DRIFT_RECENT_WINDOW,
        details=details,
    )
