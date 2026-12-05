"""Export MLflow experiment runs to a Git-friendly JSON evidence artifact."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mlflow.tracking import MlflowClient

from src.ml.train import _normalize_tracking_uri


def export_mlflow_runs(
    tracking_uri: str,
    output_path: str | Path,
    experiment_name: str = "nvda-direction",
) -> dict[str, Any]:
    """Export MLflow runs for the target experiment to JSON."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    client = MlflowClient(tracking_uri=_normalize_tracking_uri(tracking_uri))
    exp = client.get_experiment_by_name(experiment_name)
    runs_out: list[dict[str, Any]] = []
    if exp is not None:
        runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time ASC"])
        for r in runs:
            runs_out.append(
                {
                    "run_id": r.info.run_id,
                    "run_name": r.info.run_name,
                    "status": r.info.status,
                    "start_time_ms": r.info.start_time,
                    "end_time_ms": r.info.end_time,
                    "artifact_uri": r.info.artifact_uri,
                    "params": dict(r.data.params),
                    "metrics": dict(r.data.metrics),
                    "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
                }
            )
    payload = {
        "experiment_name": experiment_name,
        "experiment_id": exp.experiment_id if exp else None,
        "run_count": len(runs_out),
        "runs": runs_out,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MLflow runs to JSON.")
    parser.add_argument("--tracking-uri", default="sqlite:///artifacts/mlflow.db")
    parser.add_argument("--output", default="evidence/mlflow_runs.json")
    parser.add_argument("--experiment", default="nvda-direction")
    args = parser.parse_args()
    res = export_mlflow_runs(args.tracking_uri, args.output, args.experiment)
    print(f"Exported {res['run_count']} MLflow runs to {args.output}")


if __name__ == "__main__":
    main()
