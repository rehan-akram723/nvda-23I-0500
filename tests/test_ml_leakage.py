"""Tests for strict causal features, date/label leakage prevention, baseline, quality gate, and rollback."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from src.data.ingestion import load_csv_to_bars
from src.ml.features import (
    MIN_LOOKBACK,
    build_features,
    build_inference_row,
    build_supervised_dataset,
)
from src.ml.metrics import causal_baseline_probs, evaluate_predictions
from src.ml.registry import ModelRegistry, evaluate_quality_gate, predict_probability
from src.ml.train import train_and_evaluate


def _synthetic_bars(n: int = 160) -> list[dict]:
    rng = np.random.default_rng(123)
    bars: list[dict] = []
    price = 100.0
    from datetime import date, timedelta

    d = date(2024, 1, 2)
    for _ in range(n):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        ret = float(rng.normal(0.001, 0.015))
        open_p = price
        close_p = max(1.0, round(open_p * (1.0 + ret), 4))
        high_p = round(max(open_p, close_p) * 1.01, 4)
        low_p = round(min(open_p, close_p) * 0.99, 4)
        vol = int(rng.integers(50_000_000, 150_000_000))
        bars.append(
            {
                "date": d.isoformat(),
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol,
            }
        )
        price = close_p
        d += timedelta(days=1)
    return bars


def test_features_are_strictly_causal_no_future_leakage() -> None:
    bars_orig = _synthetic_bars(80)
    bars_mut = copy.deepcopy(bars_orig)
    t = 45
    # Drastically mutate all rows strictly after index t
    for i in range(t + 1, len(bars_mut)):
        bars_mut[i]["open"] *= 3.5
        bars_mut[i]["high"] *= 4.0
        bars_mut[i]["low"] *= 2.5
        bars_mut[i]["close"] *= 3.8
        bars_mut[i]["volume"] *= 10

    feat_orig = build_features(bars_orig)
    feat_mut = build_features(bars_mut)
    pd_cols = [c for c in feat_orig.columns if c != "date"]
    np.testing.assert_allclose(
        feat_orig.iloc[: t + 1][pd_cols].to_numpy(dtype=float),
        feat_mut.iloc[: t + 1][pd_cols].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_supervised_dataset_excludes_final_row_and_sets_cutoff_and_tie_down() -> None:
    bars = _synthetic_bars(50)
    # Force an exact tie at index 30 -> 31 so label at t=30 must be 0 (DOWN)
    bars[31]["close"] = bars[30]["close"]
    bars[31]["high"] = max(bars[31]["high"], bars[31]["close"])
    bars[31]["low"] = min(bars[31]["low"], bars[31]["close"])

    X, y, feature_dates, trained_through = build_supervised_dataset(bars)
    assert len(X) == len(bars) - 1 - MIN_LOOKBACK
    assert len(y) == len(X)
    assert bars[-1]["date"] not in feature_dates
    assert trained_through == bars[-1]["date"]
    tie_idx = feature_dates.index(bars[30]["date"])
    assert y[tie_idx] == 0


def test_causal_baseline_probs_and_direction_tie_rule() -> None:
    closes = np.array([10.0, 11.0, 11.0, 12.0, 10.0])  # transitions: 1, 0, 1, 0
    probs = causal_baseline_probs(closes, window=60)
    assert probs[0] == 0.5
    assert probs[1] == pytest.approx(0.95)  # 1/1 clipped to 0.95
    assert probs[2] == pytest.approx(0.5)   # 1/2
    assert probs[3] == pytest.approx(2.0 / 3.0)
    assert probs[4] == pytest.approx(0.5)   # 2/4

    metrics = evaluate_predictions(
        y_true=np.array([0, 1]),
        prob_up=np.array([0.5, 0.5001]),  # 0.50 -> DOWN (0), 0.5001 -> UP (1)
    )
    assert metrics["raw_accuracy"] == pytest.approx(1.0)


def test_quality_gate_promotion_rejection_and_rollback(tmp_path: Path) -> None:
    bars = _synthetic_bars(200)
    model_dir = tmp_path / "models"
    evidence_dir = tmp_path / "evidence"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    res1 = train_and_evaluate(
        bars=bars,
        model_family="logreg",
        model_version="nvda-test-v1",
        model_dir=model_dir,
        tracking_uri=tracking_uri,
        evidence_dir=evidence_dir,
        trigger="test_init",
    )
    assert res1["promoted"] is True

    # Bad candidate gate fails and does not replace active model
    bad_gate = evaluate_quality_gate(
        candidate_metrics={"brier_score": 0.45, "baseline_brier_score": 0.25},
        incumbent_metrics=res1["validation_metrics"],
    )
    assert not bad_gate.passed

    registry = ModelRegistry(model_dir)
    bundle_v1, meta_v1 = registry.load_active_bundle()
    assert meta_v1["model_version"] == "nvda-test-v1"

    # Simulate promoting a v2 and rolling back to v1
    meta_v2 = registry.save_candidate(
        model_version="nvda-test-v2",
        bundle={**bundle_v1, "model_version": "nvda-test-v2"},
        metadata={"model_family": "logreg", "trained_through": meta_v1["trained_through"]},
    )
    registry.promote("nvda-test-v2", meta_v2, trigger="test_upgrade")
    assert registry.get_active_metadata()["model_version"] == "nvda-test-v2"

    restored = registry.rollback(reason="test_rollback")
    assert restored["model_version"] == "nvda-test-v1"
    assert registry.get_active_metadata()["model_version"] == "nvda-test-v1"


def test_active_committed_model_reloads_and_predicts_valid_probability() -> None:
    registry = ModelRegistry("artifacts/models")
    bundle, meta = registry.load_active_bundle()
    assert len(meta["model_sha256"]) == 64

    bars = load_csv_to_bars("data/nvda.csv")
    X_latest, as_of = build_inference_row(bars)
    prob_up, direction = predict_probability(bundle, X_latest)
    assert as_of == bars[-1]["date"]
    assert np.isfinite(prob_up)
    assert 0.0 <= prob_up <= 1.0
    assert direction in {"UP", "DOWN"}
    assert direction == ("UP" if prob_up > 0.5 else "DOWN")
