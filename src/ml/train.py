"""Chronological MLflow-tracked model training, evaluation, quality gate, and manifest generation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BASELINE_WINDOW, Settings
from src.data.ingestion import load_csv_to_bars
from src.data.validation import compute_canonical_data_sha256, validate_bars
from src.ml.features import FEATURE_COLUMNS, build_supervised_dataset
from src.ml.metrics import causal_baseline_probs, evaluate_predictions
from src.ml.registry import ModelRegistry, evaluate_quality_gate


def _build_pipeline(model_family: str) -> tuple[Pipeline, dict[str, Any]]:
    if model_family == "logreg":
        params = {"model_family": "logreg", "C": 0.1, "max_iter": 1000, "random_state": 42}
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=42)),
            ]
        )
        return pipe, params
    if model_family == "rf":
        params = {
            "model_family": "rf",
            "n_estimators": 120,
            "max_depth": 4,
            "min_samples_leaf": 20,
            "random_state": 42,
        }
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=4,
                        min_samples_leaf=20,
                        random_state=42,
                    ),
                ),
            ]
        )
        return pipe, params
    raise ValueError(f"Unsupported model_family '{model_family}'. Use 'logreg' or 'rf'.")


def _normalize_tracking_uri(tracking_uri: str) -> str:
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri[len("sqlite:///"):])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return tracking_uri
    if tracking_uri.startswith(("http://", "https://", "sqlite:")):
        return tracking_uri
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    if tracking_uri.startswith("file:"):
        return tracking_uri
    return Path(tracking_uri).resolve().as_uri()


def _read_dvc_md5(dvc_file: str | Path = "data/nvda.csv.dvc") -> str | None:
    p = Path(dvc_file)
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- md5:") or s.startswith("md5:"):
            return s.split(":", 1)[1].strip()
    return None


def train_and_evaluate(
    bars: list[dict[str, Any]],
    model_family: str,
    model_version: str,
    model_dir: str | Path,
    tracking_uri: str,
    dvc_md5: str | None = None,
    evidence_dir: str | Path | None = None,
    trigger: str = "manual_train",
    experiment_name: str = "nvda-direction",
) -> dict[str, Any]:
    """Train chronologically, evaluate out-of-sample, log MLflow run, and apply quality gate."""
    val_res = validate_bars(bars, require_chronological=True)
    if not val_res.is_valid:
        raise ValueError(f"Cannot train on invalid bars: {val_res.errors[:5]}")

    clean_bars = val_res.valid_bars
    data_sha256 = compute_canonical_data_sha256(clean_bars)
    X, y, feature_dates, trained_through = build_supervised_dataset(clean_bars)

    split_idx = int(len(X) * 0.8)
    if split_idx < 30 or (len(X) - split_idx) < 20:
        raise ValueError(f"Insufficient rows for 80/20 chronological split: total={len(X)}")

    X_train, y_train = X.iloc[:split_idx], y[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y[split_idx:]

    closes = np.array([float(b["close"]) for b in clean_bars], dtype=float)
    all_base_probs = causal_baseline_probs(closes, window=BASELINE_WINDOW)
    # Map feature_dates back to original bar indices for exact baseline alignment
    date_to_idx = {b["date"]: idx for idx, b in enumerate(clean_bars)}
    val_bar_indices = [date_to_idx[d] for d in feature_dates[split_idx:]]
    val_base_probs = all_base_probs[val_bar_indices]

    eval_pipe, params = _build_pipeline(model_family)
    eval_pipe.fit(X_train, y_train)
    up_idx = list(eval_pipe.classes_).index(1)
    val_probs = eval_pipe.predict_proba(X_val)[:, up_idx]
    val_metrics = evaluate_predictions(y_val, val_probs, baseline_prob_up=val_base_probs)

    # Re-evaluate incumbent on X_val only if incumbent's trained_through strictly precedes val_start_date;
    # otherwise use its stored out-of-sample validation metrics to avoid in-sample leakage.
    registry = ModelRegistry(model_dir)
    incumbent_meta = registry.get_active_metadata()
    incumbent_metrics: dict[str, Any] | None = None
    val_start_date = feature_dates[split_idx]
    if incumbent_meta is not None:
        inc_cutoff = str(incumbent_meta.get("trained_through") or "")
        if inc_cutoff and inc_cutoff < val_start_date:
            try:
                inc_bundle, _ = registry.load_active_bundle()
                inc_pipe = inc_bundle["pipeline"]
                inc_up = list(inc_pipe.classes_).index(1)
                inc_probs = inc_pipe.predict_proba(X_val[inc_bundle["feature_columns"]])[:, inc_up]
                incumbent_metrics = evaluate_predictions(y_val, inc_probs, baseline_prob_up=val_base_probs)
            except Exception:
                incumbent_metrics = incumbent_meta.get("validation_metrics")
        else:
            incumbent_metrics = incumbent_meta.get("validation_metrics")

    # Fit final serving pipeline on full supervised dataset <= trained_through
    serving_pipe, _ = _build_pipeline(model_family)
    serving_pipe.fit(X, y)

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(_normalize_tracking_uri(tracking_uri))
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_version) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                **params,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_total_supervised": int(len(X)),
                "val_start_date": feature_dates[split_idx],
                "val_end_date": feature_dates[-1],
                "trained_through": trained_through,
            }
        )
        mlflow.log_metrics(
            {
                "val_brier_score": float(val_metrics["brier_score"]),
                "val_raw_accuracy": float(val_metrics["raw_accuracy"]),
                "val_baseline_brier": float(val_metrics["baseline_brier_score"]),
                "val_brier_skill": float(val_metrics["brier_skill"]),
                "val_instructor_skill_points": float(val_metrics["instructor_skill_points"]),
                **(
                    {"val_balanced_accuracy": float(val_metrics["balanced_accuracy"])}
                    if val_metrics["balanced_accuracy"] is not None
                    else {}
                ),
            }
        )
        mlflow.set_tags(
            {
                "model_version": model_version,
                "model_family": model_family,
                "data_sha256": str(data_sha256),
                "dvc_md5": str(dvc_md5 or ""),
                "trained_through": trained_through,
                "trigger": trigger,
            }
        )

        bundle = {
            "pipeline": serving_pipe,
            "feature_columns": list(FEATURE_COLUMNS),
            "model_version": model_version,
            "model_family": model_family,
            "trained_through": trained_through,
            "data_sha256": data_sha256,
        }
        cand_meta = registry.save_candidate(
            model_version=model_version,
            bundle=bundle,
            metadata={
                "model_family": model_family,
                "trained_through": trained_through,
                "data_sha256": data_sha256,
                "dvc_md5": dvc_md5,
                "mlflow_run_id": run_id,
                "validation_metrics": val_metrics,
                "params": params,
            },
        )
        mlflow.log_artifact(cand_meta["model_path"], artifact_path="model")

        gate = evaluate_quality_gate(val_metrics, incumbent_metrics=incumbent_metrics)
        if gate.passed:
            active_meta = registry.promote(model_version, cand_meta, trigger=trigger)
            mlflow.set_tag("promoted", "true")
            if evidence_dir is not None:
                ev_dir = Path(evidence_dir)
                ev_dir.mkdir(parents=True, exist_ok=True)
                (ev_dir / "model_manifest.json").write_text(
                    json.dumps(active_meta, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
        else:
            registry.reject(model_version, cand_meta, reason=gate.reason, trigger=trigger)
            mlflow.set_tag("promoted", "false")
            mlflow.set_tag("reject_reason", gate.reason)

    return {
        "model_version": model_version,
        "model_family": model_family,
        "mlflow_run_id": run_id,
        "model_sha256": cand_meta["model_sha256"],
        "trained_through": trained_through,
        "data_sha256": data_sha256,
        "validation_metrics": val_metrics,
        "promoted": gate.passed,
        "gate_reason": gate.reason,
        "gate_criteria": gate.criteria,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate NVDA direction models.")
    parser.add_argument("--dataset", default=None, help="Path to canonical NVDA CSV.")
    parser.add_argument("--model-dir", default=None, help="Model registry directory.")
    parser.add_argument("--evidence-dir", default=None, help="Evidence directory for manifest.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI.")
    args = parser.parse_args()

    settings = Settings.from_env()
    dataset_path = args.dataset or settings.dataset_path
    model_dir = args.model_dir or settings.model_dir
    evidence_dir = args.evidence_dir or settings.evidence_path
    tracking_uri = args.tracking_uri or settings.mlflow_tracking_uri

    bars: list[dict[str, Any]] | None = None
    state_file = Path(evidence_dir) / "state.json"
    if settings.data_mode == "replay" and state_file.exists():
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        hist = state_data.get("history_bars")
        if isinstance(hist, list) and hist:
            bars = hist

    if bars is None:
        bars = load_csv_to_bars(dataset_path)
    dvc_md5 = _read_dvc_md5()

    runs = [
        ("logreg", "nvda-v1-logreg"),
        ("rf", "nvda-v2-rf"),
    ]
    results = []
    for family, version in runs:
        res = train_and_evaluate(
            bars=bars,
            model_family=family,
            model_version=version,
            model_dir=model_dir,
            tracking_uri=tracking_uri,
            dvc_md5=dvc_md5,
            evidence_dir=evidence_dir,
            trigger="initial_training",
        )
        results.append(res)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
