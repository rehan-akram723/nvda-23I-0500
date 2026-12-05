"""Durable JSONL logs, snapshot archival, and atomic state persistence under EVIDENCE_PATH."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_rfc3339() -> str:
    """Return current UTC timestamp formatted as RFC 3339."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value or "unknown")


def _default_state() -> dict[str, Any]:
    return {
        "last_event_id": None,
        "last_action": None,
        "state": "IDLE",
        "drift_detected": False,
        "last_receipt_id": None,
        "latest_prediction": None,
        "predictions": {},
        "history_bars": [],
        "matured_outcomes": [],
        "matured_event_keys": [],
        "pending_evidence": [],
        "blocked_retrain": {"pending": False, "trigger_evidence_id": None, "event_id": None},
        "retrained_as_of_dates": [],
        "evidence_counter": 0,
    }


class EvidenceStore:
    """Thread-safe/atomic filesystem persistence for evidence JSONL logs, snapshots, and state."""

    def __init__(self, evidence_dir: str | Path) -> None:
        self.evidence_dir = Path(evidence_dir)
        self.snapshots_dir = self.evidence_dir / "snapshots"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_log_path = self.evidence_dir / "predictions.jsonl"
        self.agent_events_log_path = self.evidence_dir / "agent_events.jsonl"
        self.agent_receipts_log_path = self.evidence_dir / "agent_receipts.jsonl"
        self.state_path = self.evidence_dir / "state.json"

    def is_writable(self) -> bool:
        """Check whether the evidence directory is writable."""
        try:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            probe = self.evidence_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return True
        except OSError:
            return False

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append_prediction_log(
        self,
        *,
        roll_no: str,
        session_id: str,
        event_id: str,
        attempt_no: int,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
        timestamp_utc: str | None = None,
    ) -> None:
        """Append one prediction submission attempt record to predictions.jsonl."""
        self._append_jsonl(
            self.predictions_log_path,
            {
                "timestamp_utc": timestamp_utc or utc_now_rfc3339(),
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "attempt_no": attempt_no,
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            },
        )

    def append_agent_event(
        self,
        *,
        roll_no: str,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: dict[str, Any],
        timestamp_utc: str | None = None,
    ) -> None:
        """Append one operational trace record to agent_events.jsonl."""
        self._append_jsonl(
            self.agent_events_log_path,
            {
                "timestamp_utc": timestamp_utc or utc_now_rfc3339(),
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "action": action,
                "outcome": outcome,
                "model_version": model_version,
                "details": details,
            },
        )

    def append_agent_receipt(
        self,
        *,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
        timestamp_utc: str | None = None,
    ) -> None:
        """Append one central evidence submission attempt record to agent_receipts.jsonl."""
        self._append_jsonl(
            self.agent_receipts_log_path,
            {
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "timestamp_utc": timestamp_utc or utc_now_rfc3339(),
                "error": error,
            },
        )

    def archive_snapshot(self, session_id: str, event_id: str, raw_response: dict[str, Any]) -> str:
        """Persist raw received snapshot once (never overwrite an earlier received snapshot for the same event)."""
        filename = f"{_safe_filename(session_id)}_{_safe_filename(event_id)}.json"
        dest = self.snapshots_dir / filename
        if not dest.exists():
            dest.write_text(json.dumps(raw_response, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(dest).replace("\\", "/")

    def load_state(self) -> dict[str, Any]:
        """Load persisted agent state or return defaults if none exists."""
        defaults = _default_state()
        if not self.state_path.exists():
            return defaults
        loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        for k, v in defaults.items():
            loaded.setdefault(k, v)
        return loaded

    def save_state(self, state: dict[str, Any]) -> None:
        """Atomically persist agent state to state.json."""
        tmp = self.evidence_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)
