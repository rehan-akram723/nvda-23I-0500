"""Model registry, SHA-256 verification, quality gate, promotion, and rollback management."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Frozen quality-gate policy constants
MAX_ALLOWED_BRIER: float = 0.265
MAX_BRIER_ABOVE_BASELINE: float = 0.015
MAX_INCUMBENT_DEGRADATION: float = 0.0


@dataclass(frozen=True)
class QualityGateResult:
    """Outcome of candidate model quality gate evaluation."""

    passed: bool
    reason: str
    criteria: dict[str, Any]


def file_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a serialized artifact file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_quality_gate(
    candidate_metrics: dict[str, Any],
    incumbent_metrics: dict[str, Any] | None = None,
) -> QualityGateResult:
    """Evaluate whether a candidate model passes frozen deployment criteria."""
    cand_brier = float(candidate_metrics["brier_score"])
    base_brier = candidate_metrics.get("baseline_brier_score")
    criteria: dict[str, Any] = {
        "candidate_brier": cand_brier,
        "max_allowed_brier": MAX_ALLOWED_BRIER,
        "baseline_brier": base_brier,
        "max_brier_above_baseline": MAX_BRIER_ABOVE_BASELINE,
        "incumbent_brier": float(incumbent_metrics["brier_score"]) if incumbent_metrics else None,
        "max_incumbent_degradation": MAX_INCUMBENT_DEGRADATION,
    }

    if not np.isfinite(cand_brier) or cand_brier > MAX_ALLOWED_BRIER:
        return QualityGateResult(
            passed=False,
            reason=f"candidate_brier={cand_brier:.6f} exceeds MAX_ALLOWED_BRIER={MAX_ALLOWED_BRIER}",
            criteria=criteria,
        )

    if base_brier is not None and cand_brier > float(base_brier) + MAX_BRIER_ABOVE_BASELINE:
        return QualityGateResult(
            passed=False,
            reason=(
                f"candidate_brier={cand_brier:.6f} exceeds baseline+margin="
                f"{float(base_brier) + MAX_BRIER_ABOVE_BASELINE:.6f}"
            ),
            criteria=criteria,
        )

    if incumbent_metrics is not None:
        inc_brier = float(incumbent_metrics["brier_score"])
        if cand_brier > inc_brier + MAX_INCUMBENT_DEGRADATION:
            return QualityGateResult(
                passed=False,
                reason=(
                    f"candidate_brier={cand_brier:.6f} worse than incumbent_brier={inc_brier:.6f}"
                ),
                criteria=criteria,
            )

    return QualityGateResult(passed=True, reason="ALL_CRITERIA_PASSED", criteria=criteria)


class ModelRegistry:
    """Filesystem-backed versioned model registry with atomic active pointer and rollback."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.active_path = self.model_dir / "active_model.json"
        self.history_path = self.model_dir / "history.jsonl"

    def _append_history(self, record: dict[str, Any]) -> None:
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def save_candidate(
        self,
        model_version: str,
        bundle: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist candidate model bundle and metadata with exact artifact SHA-256."""
        version_dir = self.model_dir / model_version
        version_dir.mkdir(parents=True, exist_ok=True)
        model_file = version_dir / "model.joblib"
        joblib.dump(bundle, model_file)

        sha = file_sha256(model_file)
        full_meta = {
            **metadata,
            "model_version": model_version,
            "model_path": str(model_file).replace("\\", "/"),
            "model_sha256": sha,
            "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (version_dir / "metadata.json").write_text(
            json.dumps(full_meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return full_meta

    def get_active_metadata(self) -> dict[str, Any] | None:
        """Return currently active model metadata, or None if no model has been promoted."""
        if not self.active_path.exists():
            return None
        return json.loads(self.active_path.read_text(encoding="utf-8"))

    def get_version_metadata(self, model_version: str) -> dict[str, Any] | None:
        meta_path = self.model_dir / model_version / "metadata.json"
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def promote(self, model_version: str, metadata: dict[str, Any], trigger: str = "training") -> dict[str, Any]:
        """Promote a candidate model to active serving status while retaining previous version for rollback."""
        prev = self.get_active_metadata()
        active_record = {
            **metadata,
            "model_version": model_version,
            "previous_model_version": prev["model_version"] if prev else None,
            "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trigger": trigger,
        }
        tmp_path = self.model_dir / "active_model.json.tmp"
        tmp_path.write_text(json.dumps(active_record, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(self.active_path)

        self._append_history(
            {
                "timestamp_utc": active_record["promoted_at_utc"],
                "action": "PROMOTE",
                "model_version": model_version,
                "previous_model_version": active_record["previous_model_version"],
                "model_sha256": active_record.get("model_sha256"),
                "trigger": trigger,
            }
        )
        return active_record

    def reject(self, model_version: str, metadata: dict[str, Any], reason: str, trigger: str = "training") -> None:
        """Record candidate rejection without altering the active serving model."""
        self._append_history(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "action": "REJECT",
                "model_version": model_version,
                "model_sha256": metadata.get("model_sha256"),
                "reason": reason,
                "trigger": trigger,
                "validation_metrics": metadata.get("validation_metrics"),
            }
        )

    def rollback(self, reason: str = "manual_or_fallback") -> dict[str, Any]:
        """Restore the previously active model version."""
        current = self.get_active_metadata()
        if current is None or not current.get("previous_model_version"):
            raise ValueError("No previous model version available for rollback.")

        prev_version = str(current["previous_model_version"])
        prev_meta = self.get_version_metadata(prev_version)
        if prev_meta is None:
            raise FileNotFoundError(f"Previous model metadata missing for '{prev_version}'.")

        restored = {
            **prev_meta,
            "previous_model_version": current["model_version"],
            "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trigger": f"rollback:{reason}",
        }
        tmp_path = self.model_dir / "active_model.json.tmp"
        tmp_path.write_text(json.dumps(restored, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(self.active_path)

        self._append_history(
            {
                "timestamp_utc": restored["promoted_at_utc"],
                "action": "ROLLBACK",
                "from_version": current["model_version"],
                "to_version": prev_version,
                "reason": reason,
            }
        )
        return restored

    def load_active_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load active model bundle and metadata, verifying SHA-256 integrity."""
        meta = self.get_active_metadata()
        if meta is None:
            raise FileNotFoundError("No active promoted model found.")
        model_path = Path(meta["model_path"])
        if not model_path.is_absolute() and not model_path.exists():
            candidate = self.model_dir / meta["model_version"] / "model.joblib"
            if candidate.exists():
                model_path = candidate
        if not model_path.exists():
            raise FileNotFoundError(f"Active model file not found: {model_path}")

        actual_sha = file_sha256(model_path)
        if actual_sha != meta.get("model_sha256"):
            raise ValueError(
                f"Active model SHA-256 mismatch for {meta['model_version']}: "
                f"expected {meta.get('model_sha256')}, got {actual_sha}"
            )
        bundle = joblib.load(model_path)
        return bundle, meta


def predict_probability(bundle: dict[str, Any], X_row: pd.DataFrame) -> tuple[float, str]:
    """Predict finite probability_up in [0, 1] and direction ('UP' iff > 0.5 else 'DOWN')."""
    pipeline = bundle["pipeline"]
    cols = bundle["feature_columns"]
    probs = pipeline.predict_proba(X_row[cols])
    classes = list(pipeline.classes_)
    up_idx = classes.index(1)
    prob_up = float(probs[0, up_idx])
    if not np.isfinite(prob_up):
        raise ValueError(f"Model produced non-finite probability: {prob_up!r}")
    prob_up = float(np.clip(prob_up, 0.0, 1.0))
    direction = "UP" if prob_up > 0.5 else "DOWN"
    return prob_up, direction
