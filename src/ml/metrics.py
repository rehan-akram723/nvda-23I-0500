"""Causal baseline probabilities and out-of-sample evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss


def causal_baseline_probs(closes: np.ndarray, window: int = 60) -> np.ndarray:
    """Compute causal baseline P(UP) at each bar using up to `window` past transitions, clipped to [0.05, 0.95]."""
    n = len(closes)
    probs = np.empty(n, dtype=float)
    if n == 0:
        return probs
    probs[0] = 0.5
    transitions = (closes[1:] > closes[:-1]).astype(float)
    for t in range(1, n):
        start = max(0, t - window)
        frac = float(np.mean(transitions[start:t]))
        probs[t] = float(np.clip(frac, 0.05, 0.95))
    return probs


def evaluate_predictions(
    y_true: np.ndarray,
    prob_up: np.ndarray,
    baseline_prob_up: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Evaluate binary probabilistic predictions using Brier score, accuracy, and balanced accuracy."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(prob_up, dtype=float)
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        raise ValueError("y_true and prob_up must be non-empty arrays of equal length.")
    if not np.isfinite(p_arr).all() or np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("prob_up values must be finite and in [0, 1].")

    y_pred = (p_arr > 0.5).astype(int)
    brier = float(brier_score_loss(y_arr, p_arr))
    raw_acc = float(accuracy_score(y_arr, y_pred))
    bal_acc = float(balanced_accuracy_score(y_arr, y_pred)) if len(np.unique(y_arr)) == 2 else None

    result: dict[str, float | int | None] = {
        "n_samples": int(len(y_arr)),
        "brier_score": brier,
        "raw_accuracy": raw_acc,
        "balanced_accuracy": bal_acc,
        "coverage": 1.0,
    }

    if baseline_prob_up is not None:
        base_arr = np.asarray(baseline_prob_up, dtype=float)
        base_brier = float(brier_score_loss(y_arr, base_arr))
        if base_brier > 0.0:
            skill = 1.0 - (brier / base_brier)
            points = 2.0 * float(np.clip(skill, 0.0, 1.0))
        else:
            skill = 0.0
            points = 2.0 if brier == 0.0 else 0.0
        result["baseline_brier_score"] = base_brier
        result["brier_skill"] = float(skill)
        result["instructor_skill_points"] = points

    return result
