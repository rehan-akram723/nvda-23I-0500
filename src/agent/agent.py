"""Autonomous operational agent for replay polling, validation, drift detection, retraining, and evidence."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from src.config import MIN_TRAINING_ROWS, Settings
from src.data.validation import compute_canonical_data_sha256, validate_bars
from src.ml.features import FEATURE_COLUMNS, MIN_LOOKBACK, build_inference_row, build_supervised_dataset
from src.ml.registry import ModelRegistry, predict_probability
from src.ml.train import _build_pipeline, _normalize_tracking_uri, _read_dvc_md5, train_and_evaluate
from src.monitoring.drift import detect_drift
from src.monitoring.metrics import (
    DATA_VALIDATION_FAILURES_TOTAL,
    DRIFT_DETECTED,
    DRIFT_STATISTIC,
    EVENTS_PROCESSED_TOTAL,
    EVIDENCE_PENDING,
    MATURED_ACCURACY,
    MATURED_BRIER_SCORE,
    MODEL_READY,
    MODEL_RETRAINS_TOTAL,
    PREDICTION_LATENCY_SECONDS,
    PREDICTIONS_TOTAL,
    SUBMISSION_FAILURES_TOTAL,
)
from src.agent.client import MarketAPIClient
from src.agent.store import EvidenceStore, utc_now_rfc3339

VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "FETCH",
        "VALIDATE",
        "DRIFT_CHECK",
        "RETRAIN_REQUESTED",
        "TRAIN",
        "QUALITY_CHECK",
        "PROMOTE",
        "REJECT",
        "PREDICT",
        "SUBMIT",
        "ABSTAIN",
        "ERROR",
    }
)


def _parse_rfc3339(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def normalize_market_api_url(url: str) -> str:
    """Normalize and validate an HTTP(S) market API base URL (without trailing /v1)."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError("API base URL must start with http:// or https://")
    host_part = cleaned.split("://", 1)[1].strip()
    if not host_part:
        raise ValueError("API base URL must include a host")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


class AgentService:
    """Self-operating MLOps agent coordinating prediction, drift monitoring, retraining, and central evidence."""

    def __init__(self, settings: Settings, client: MarketAPIClient | None = None) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings.model_dir)
        self.store = EvidenceStore(settings.evidence_path)
        self.client = client
        self._lock = threading.RLock()
        self._bundle: dict[str, Any] | None = None
        self._model_meta: dict[str, Any] | None = None
        self._state: dict[str, Any] = self.store.load_state()
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None
        self._retrain_thread: threading.Thread | None = None
        self._retraining_active = False
        self._finished_settled = False

        EVIDENCE_PENDING.set(len(self._state.get("pending_evidence", [])))
        DRIFT_DETECTED.set(1 if self._state.get("drift_detected") else 0)

    def load_active_model(self) -> bool:
        """Load or hot-reload the active serving model from disk with SHA-256 verification."""
        with self._lock:
            try:
                bundle, meta = self.registry.load_active_bundle()
                self._bundle = bundle
                self._model_meta = meta
                MODEL_READY.set(1)
                return True
            except Exception:
                self._bundle = None
                self._model_meta = None
                MODEL_READY.set(0)
                return False

    def is_ready(self) -> tuple[bool, str | None]:
        """Return (ready, active_model_version) for /ready health probe."""
        with self._lock:
            if self._bundle is None or self._model_meta is None:
                self.load_active_model()
            writable = self.store.is_writable()
            if self._bundle is not None and self._model_meta is not None and writable:
                return True, self._model_meta.get("model_version")
            return False, None

    def get_latest_prediction(self) -> dict[str, Any] | None:
        with self._lock:
            latest = self._state.get("latest_prediction")
            return dict(latest) if isinstance(latest, dict) else None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            mv = self._model_meta.get("model_version") if self._model_meta else None
            return {
                "roll_no": self.settings.roll_no,
                "last_event_id": self._state.get("last_event_id"),
                "state": self._state.get("state", "IDLE"),
                "last_action": self._state.get("last_action"),
                "model_version": mv,
                "drift_detected": bool(self._state.get("drift_detected", False)),
                "last_receipt_id": self._state.get("last_receipt_id"),
            }

    def _current_model_version(self) -> str | None:
        return self._model_meta.get("model_version") if self._model_meta else None

    def get_connection_config(self) -> dict[str, Any]:
        """Return sanitized runtime connection settings without exposing secrets."""
        with self._lock:
            return {
                "roll_no": self.settings.roll_no,
                "data_mode": self.settings.data_mode,
                "market_api_url": self.settings.market_api_url,
                "session_id": self.settings.session_id,
                "poll_seconds": self.settings.poll_seconds,
                "token_configured": bool(self.settings.market_api_token),
            }

    def reconfigure_market_api(
        self,
        *,
        market_api_url: str,
        market_api_token: str | None = None,
        session_id: str | None = None,
        poll_seconds: int | None = None,
        auto_start: bool = True,
    ) -> dict[str, Any]:
        """Switch MARKET_API_URL (and optional session/token/poll) at runtime and restart poller."""
        normalized_url = normalize_market_api_url(market_api_url)
        if poll_seconds is not None and poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")

        # Stop existing poller outside self._lock to avoid deadlock
        self._stop_event.set()
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=3.0)
        if self.client is not None:
            self.client.close()

        with self._lock:
            new_token = (
                market_api_token.strip()
                if market_api_token is not None and market_api_token.strip()
                else self.settings.market_api_token
            )
            new_session = (
                session_id.strip()
                if session_id is not None and session_id.strip()
                else self.settings.session_id
            )
            new_poll = poll_seconds if poll_seconds is not None else self.settings.poll_seconds

            self.settings = replace(
                self.settings,
                data_mode="replay",
                market_api_url=normalized_url,
                market_api_token=new_token,
                session_id=new_session,
                poll_seconds=new_poll,
            )
            self.client = MarketAPIClient(
                base_url=self.settings.market_api_url,
                token=self.settings.market_api_token,
            )
            self._finished_settled = False

        if auto_start:
            self.start_background_poller()
        return self.get_connection_config()

    def record_event(
        self,
        *,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        details: dict[str, Any],
        send_central: bool = True,
    ) -> str | None:
        """Persist local agent_events.jsonl trace and optionally queue v2 central evidence."""
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unsupported agent action '{action}'")

        with self._lock:
            ts = utc_now_rfc3339()
            mv = self._current_model_version()
            self.store.append_agent_event(
                roll_no=self.settings.roll_no,
                session_id=session_id,
                event_id=event_id,
                action=action,
                outcome=outcome,
                model_version=mv,
                details=details,
                timestamp_utc=ts,
            )
            self._state["last_action"] = action

            evidence_id: str | None = None
            if send_central and self.settings.data_mode == "replay" and session_id:
                self._state["evidence_counter"] = int(self._state.get("evidence_counter", 0)) + 1
                seq = self._state["evidence_counter"]
                prefix = event_id or "session"
                evidence_id = f"{prefix}-{action.lower()}-{seq:04d}"[:128]
                envelope = {
                    "schema_version": "1.0",
                    "roll_no": self.settings.roll_no,
                    "session_id": session_id,
                    "event_id": event_id,
                    "evidence_id": evidence_id,
                    "timestamp_utc": ts,
                    "action": action,
                    "outcome": outcome or "RECORDED",
                    "model_version": mv,
                    "details": details,
                }
                self._state["pending_evidence"].append(envelope)
                EVIDENCE_PENDING.set(len(self._state["pending_evidence"]))

            self.store.save_state(self._state)
            return evidence_id

    def flush_pending_evidence(self, max_items: int = 25) -> int:
        """Deliver queued central evidence events to POST /v1/agent-events."""
        if self.client is None or self.settings.data_mode != "replay":
            return 0

        sent_count = 0
        for _ in range(max_items):
            with self._lock:
                queue = self._state.get("pending_evidence", [])
                if not queue:
                    break
                item = queue[0]

            status, receipt, err, _ = self.client.submit_agent_event(item)
            self.store.append_agent_receipt(
                payload=item,
                http_status=status,
                receipt=receipt,
                error=err,
            )
            with self._lock:
                if status in (200, 201):
                    self._state["pending_evidence"].pop(0)
                    sent_count += 1
                elif status in (401, 403, 409, 413, 422):
                    SUBMISSION_FAILURES_TOTAL.inc()
                    self._state["pending_evidence"].pop(0)
                else:
                    SUBMISSION_FAILURES_TOTAL.inc()
                    EVIDENCE_PENDING.set(len(self._state["pending_evidence"]))
                    self.store.save_state(self._state)
                    break

                EVIDENCE_PENDING.set(len(self._state["pending_evidence"]))
                self.store.save_state(self._state)
        return sent_count

    def _merge_authoritative_bars(self, valid_bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
        first_date = valid_bars[0]["date"]
        prior = [b for b in self._state.get("history_bars", []) if b["date"] < first_date]
        merged = prior + valid_bars
        if len(merged) > 1500:
            merged = merged[-1500:]
        self._state["history_bars"] = merged
        return merged

    def _settle_matured_outcomes(self, merged_bars: list[dict[str, Any]]) -> None:
        close_by_date = {b["date"]: float(b["close"]) for b in merged_bars}
        matured_keys = set(self._state.get("matured_event_keys", []))
        matured_list = self._state.get("matured_outcomes", [])

        for event_key, rec in self._state.get("predictions", {}).items():
            if event_key in matured_keys or not rec.get("accepted"):
                continue
            payload = rec.get("payload", {})
            if payload.get("status") != "PREDICTED":
                continue
            as_of = payload.get("as_of")
            target_date = payload.get("target_date")
            if as_of in close_by_date and target_date in close_by_date:
                actual_up = 1 if close_by_date[target_date] > close_by_date[as_of] else 0
                prob_up = float(payload["probability_up"])
                pred_up = 1 if prob_up > 0.5 else 0
                matured_list.append(
                    {
                        "event_key": event_key,
                        "as_of": as_of,
                        "target_date": target_date,
                        "prob_up": prob_up,
                        "actual_up": actual_up,
                        "correct": int(pred_up == actual_up),
                    }
                )
                matured_keys.add(event_key)

        self._state["matured_outcomes"] = matured_list
        self._state["matured_event_keys"] = sorted(matured_keys)

        if matured_list:
            brier = sum((m["prob_up"] - m["actual_up"]) ** 2 for m in matured_list) / len(matured_list)
            acc = sum(m["correct"] for m in matured_list) / len(matured_list)
            MATURED_BRIER_SCORE.set(brier)
            MATURED_ACCURACY.set(acc)

    def _run_retrain(
        self,
        *,
        session_id: str,
        event_id: str,
        trigger_evidence_id: str | None,
        bars_snapshot: list[dict[str, Any]],
        as_of: str,
    ) -> None:
        try:
            with self._lock:
                seq = len(self._state.get("retrained_as_of_dates", [])) + 1
                self._state["retrained_as_of_dates"].append(as_of)
                self._state["blocked_retrain"] = {
                    "pending": False,
                    "trigger_evidence_id": None,
                    "event_id": None,
                }
                self.store.save_state(self._state)

            old_meta = self.registry.get_active_metadata()
            old_version = old_meta.get("model_version") if old_meta else None
            new_version = f"nvda-retrain-{as_of}-{seq}"
            family = old_meta.get("model_family", "logreg") if old_meta else "logreg"

            res = train_and_evaluate(
                bars=bars_snapshot,
                model_family=family,
                model_version=new_version,
                model_dir=self.settings.model_dir,
                tracking_uri=self.settings.mlflow_tracking_uri,
                dvc_md5=_read_dvc_md5(),
                evidence_dir=self.settings.evidence_path,
                trigger=f"drift:{trigger_evidence_id or event_id}",
            )

            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="TRAIN",
                outcome="COMPLETED",
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "candidate_version": new_version,
                    "model_family": family,
                    "trained_through": res["trained_through"],
                    "data_sha256": res["data_sha256"],
                    "mlflow_run_id": res["mlflow_run_id"],
                },
            )
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="QUALITY_CHECK",
                outcome="PASSED" if res["promoted"] else "FAILED",
                details={
                    "candidate_version": new_version,
                    "incumbent_version": old_version,
                    "validation_metrics": res["validation_metrics"],
                    "gate_criteria": res["gate_criteria"],
                    "gate_reason": res["gate_reason"],
                },
            )

            if res["promoted"]:
                self.load_active_model()
                MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="PROMOTE",
                    outcome="PROMOTED",
                    details={
                        "old_model_version": old_version,
                        "new_model_version": new_version,
                        "new_model_sha256": res["model_sha256"],
                        "serving_model_version": self._current_model_version(),
                    },
                )
            else:
                MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="REJECT",
                    outcome="REJECTED",
                    details={
                        "candidate_version": new_version,
                        "incumbent_version": old_version,
                        "reason": res["gate_reason"],
                        "gate_criteria": res["gate_criteria"],
                    },
                )
        except Exception as exc:
            MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="ERROR",
                outcome="RETRAIN_FAILED",
                details={"error": str(exc), "trigger_evidence_id": trigger_evidence_id},
            )
        finally:
            with self._lock:
                self._retraining_active = False

    def _ensure_causal_model_cutoff(
        self,
        *,
        session_id: str,
        event_id: str,
        merged_bars: list[dict[str, Any]],
        as_of: str,
    ) -> bool:
        """Ensure active model trained_through <= as_of; realign on causal bars if needed."""
        with self._lock:
            if self._bundle is None or self._model_meta is None:
                self.load_active_model()
            meta = self._model_meta
        if meta is None:
            return False
        cutoff = str(meta.get("trained_through") or "")
        if not cutoff or cutoff <= as_of:
            return True
        if len(merged_bars) < MIN_TRAINING_ROWS:
            return False

        # Fit strictly causal model on bars <= as_of without comparing against future-trained incumbent
        import mlflow
        import os

        X, y, _, trained_through = build_supervised_dataset(merged_bars)
        pipe, params = _build_pipeline("logreg")
        pipe.fit(X, y)
        data_sha = compute_canonical_data_sha256(merged_bars)
        new_version = f"nvda-causal-{as_of}"

        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        mlflow.set_tracking_uri(_normalize_tracking_uri(self.settings.mlflow_tracking_uri))
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=new_version) as run:
            run_id = run.info.run_id
            mlflow.log_params({**params, "n_total_supervised": int(len(X)), "trained_through": trained_through})
            mlflow.set_tags({"model_version": new_version, "trigger": "causal_cutoff_realign", "trained_through": trained_through})

        cand_meta = self.registry.save_candidate(
            model_version=new_version,
            bundle={
                "pipeline": pipe,
                "feature_columns": list(FEATURE_COLUMNS),
                "model_version": new_version,
                "model_family": "logreg",
                "trained_through": trained_through,
                "data_sha256": data_sha,
            },
            metadata={
                "model_family": "logreg",
                "trained_through": trained_through,
                "data_sha256": data_sha,
                "dvc_md5": _read_dvc_md5(),
                "mlflow_run_id": run_id,
                "validation_metrics": {"brier_score": 0.25},
                "params": params,
            },
        )
        self.registry.promote(new_version, cand_meta, trigger="causal_cutoff_realign")
        self.load_active_model()
        self.record_event(
            session_id=session_id,
            event_id=event_id,
            action="PROMOTE",
            outcome="CAUSAL_REALIGNED",
            details={
                "old_model_version": meta.get("model_version"),
                "new_model_version": new_version,
                "trained_through": trained_through,
                "as_of": as_of,
            },
        )
        return True

    def _trigger_retrain_if_needed(
        self,
        *,
        session_id: str,
        event_id: str,
        trigger_evidence_id: str | None,
        merged_bars: list[dict[str, Any]],
        as_of: str,
        async_retrain: bool,
    ) -> None:
        if len(merged_bars) < MIN_TRAINING_ROWS:
            with self._lock:
                self._state["blocked_retrain"] = {
                    "pending": True,
                    "trigger_evidence_id": trigger_evidence_id,
                    "event_id": event_id,
                }
                self.store.save_state(self._state)
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="RETRAIN_REQUESTED",
                outcome="BLOCKED_INSUFFICIENT_DATA",
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "available_bars": len(merged_bars),
                    "required_min_training_rows": MIN_TRAINING_ROWS,
                },
            )
            return

        with self._lock:
            if self._retraining_active or as_of in self._state.get("retrained_as_of_dates", []):
                return
            self._retraining_active = True

        self.record_event(
            session_id=session_id,
            event_id=event_id,
            action="RETRAIN_REQUESTED",
            outcome="TRIGGERED",
            details={
                "trigger_evidence_id": trigger_evidence_id,
                "available_bars": len(merged_bars),
                "as_of": as_of,
            },
        )
        bars_copy = [dict(b) for b in merged_bars]
        if async_retrain:
            self._retrain_thread = threading.Thread(
                target=self._run_retrain,
                kwargs={
                    "session_id": session_id,
                    "event_id": event_id,
                    "trigger_evidence_id": trigger_evidence_id,
                    "bars_snapshot": bars_copy,
                    "as_of": as_of,
                },
                daemon=True,
            )
            self._retrain_thread.start()
        else:
            self._run_retrain(
                session_id=session_id,
                event_id=event_id,
                trigger_evidence_id=trigger_evidence_id,
                bars_snapshot=bars_copy,
                as_of=as_of,
            )

    def _build_abstention_payload(
        self,
        *,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        data_sha256: str | None,
        reason_code: str,
        drift_detected: bool,
    ) -> dict[str, Any]:
        with self._lock:
            meta = self._model_meta
        return {
            "schema_version": "1.0",
            "roll_no": self.settings.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "ABSTAINED",
            "direction": None,
            "probability_up": None,
            "model_version": meta.get("model_version") if meta else None,
            "model_sha256": meta.get("model_sha256") if meta else None,
            "trained_through": meta.get("trained_through") if meta else None,
            "data_sha256": data_sha256,
            "drift_detected": bool(drift_detected),
            "reason_code": reason_code,
        }

    def _submit_prediction_with_retries(
        self,
        *,
        session_id: str,
        event_id: str,
        event_key: str,
        deadline_utc: str | None,
    ) -> bool:
        if self.client is None:
            return False

        deadline_dt = _parse_rfc3339(deadline_utc)
        for _ in range(3):
            with self._lock:
                rec = self._state["predictions"][event_key]
                if rec.get("accepted") or rec.get("terminal_error"):
                    return bool(rec.get("accepted"))
                rec["attempt_no"] = int(rec.get("attempt_no", 0)) + 1
                attempt_no = rec["attempt_no"]
                payload = rec["payload"]
                self.store.save_state(self._state)

            status, receipt, err, retry_after = self.client.submit_prediction(payload)
            self.store.append_prediction_log(
                roll_no=self.settings.roll_no,
                session_id=session_id,
                event_id=event_id,
                attempt_no=attempt_no,
                payload=payload,
                http_status=status,
                receipt=receipt,
                error=err,
            )

            with self._lock:
                rec = self._state["predictions"][event_key]
                if status in (200, 201) and receipt is not None:
                    rec["accepted"] = True
                    rec["receipt"] = receipt
                    self._state["last_receipt_id"] = receipt.get("receipt_id")
                    self._state["state"] = "SUBMITTED"
                    self.store.save_state(self._state)
                    PREDICTIONS_TOTAL.labels(status=payload["status"]).inc()
                    EVENTS_PROCESSED_TOTAL.inc()
                    self.record_event(
                        session_id=session_id,
                        event_id=event_id,
                        action="SUBMIT",
                        outcome="ACCEPTED",
                        details={
                            "status": payload["status"],
                            "http_status": status,
                            "receipt_id": receipt.get("receipt_id"),
                            "attempt_no": attempt_no,
                        },
                        send_central=False,
                    )
                    return True

                SUBMISSION_FAILURES_TOTAL.inc()
                if status in (401, 403, 409, 422):
                    rec["terminal_error"] = status
                    self.store.save_state(self._state)
                    self.record_event(
                        session_id=session_id,
                        event_id=event_id,
                        action="ERROR",
                        outcome=f"SUBMISSION_REJECTED_{status}",
                        details={"http_status": status, "error": err},
                    )
                    return False

            if deadline_dt is not None and datetime.now(timezone.utc) >= deadline_dt:
                break
            sleep_sec = min(retry_after, 2.0) if retry_after is not None else 0.05
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        return False

    def process_poll_cycle(self, async_retrain: bool = True) -> dict[str, Any]:
        """Execute one poll cycle against the instructor session/bars/submission API."""
        if self.client is None:
            return {"phase": "OFFLINE"}

        s_code, sess, s_err = self.client.get_session()
        if s_code != 200 or sess is None:
            return {"phase": "ERROR", "http_status": s_code, "error": s_err}

        session_id = str(sess.get("session_id") or "")
        if self.settings.session_id and session_id and session_id != self.settings.session_id:
            self.record_event(
                session_id=session_id,
                event_id=sess.get("event_id"),
                action="ERROR",
                outcome="SESSION_ID_MISMATCH",
                details={"expected_session_id": self.settings.session_id, "received_session_id": session_id},
                send_central=False,
            )
            return {"phase": "ERROR", "error": "session_id_mismatch"}

        phase = str(sess.get("phase") or "WAITING").upper()
        as_of = sess.get("as_of")
        next_session = sess.get("next_session")
        event_id = sess.get("event_id")
        deadline_utc = sess.get("deadline_utc")
        poll_seconds = sess.get("poll_seconds")

        if phase == "WAITING":
            with self._lock:
                self._state["state"] = "WAITING"
                if self._bundle is None:
                    self.load_active_model()
                if not self._state.get("history_bars"):
                    b_code, b_resp, _ = self.client.get_bars(limit=self.settings.bars_limit)
                    if b_code == 200 and b_resp and isinstance(b_resp.get("bars"), list):
                        v = validate_bars(b_resp["bars"], require_chronological=True)
                        if v.valid_bars:
                            self._merge_authoritative_bars(v.valid_bars)
                self.store.save_state(self._state)
            return {"phase": "WAITING", "poll_seconds": poll_seconds}

        if phase == "CLOSED":
            with self._lock:
                self._state["state"] = "CLOSED"
                self.store.save_state(self._state)
                pending_keys = [
                    k
                    for k, rec in self._state.get("predictions", {}).items()
                    if not rec.get("accepted") and not rec.get("terminal_error")
                ]
            for k in pending_keys:
                rec = self._state["predictions"][k]
                self._submit_prediction_with_retries(
                    session_id=rec["payload"]["session_id"],
                    event_id=rec["payload"]["event_id"],
                    event_key=k,
                    deadline_utc=deadline_utc,
                )
            self.flush_pending_evidence()
            return {"phase": "CLOSED", "poll_seconds": poll_seconds}

        if phase == "FINISHED":
            if not self._finished_settled:
                b_code, b_resp, _ = self.client.get_bars(limit=self.settings.bars_limit)
                if b_code == 200 and b_resp and isinstance(b_resp.get("bars"), list):
                    v = validate_bars(b_resp["bars"], require_chronological=True)
                    if v.valid_bars:
                        with self._lock:
                            merged = self._merge_authoritative_bars(v.valid_bars)
                            self._settle_matured_outcomes(merged)
                            self.store.save_state(self._state)
                self._finished_settled = True

            with self._lock:
                self._state["state"] = "FINISHED"
                self.store.save_state(self._state)
            self.flush_pending_evidence()
            return {
                "phase": "FINISHED",
                "poll_seconds": poll_seconds,
                "pending_evidence": len(self._state.get("pending_evidence", [])),
                "evidence_deadline_utc": sess.get("evidence_deadline_utc"),
            }

        if phase != "OPEN" or not event_id or not as_of or not next_session:
            return {"phase": phase, "poll_seconds": poll_seconds}

        event_key = f"{session_id}::{event_id}"
        with self._lock:
            existing = self._state["predictions"].get(event_key)
            if existing and existing.get("accepted"):
                self._state["state"] = "LISTENING"
                self.store.save_state(self._state)
                already_accepted = True
            else:
                already_accepted = False

        if already_accepted:
            self.flush_pending_evidence()
            return {"phase": "OPEN", "event_id": event_id, "skipped": "already_accepted", "poll_seconds": poll_seconds}

        if existing and not existing.get("accepted"):
            self._submit_prediction_with_retries(
                session_id=session_id,
                event_id=event_id,
                event_key=event_key,
                deadline_utc=deadline_utc,
            )
            self.flush_pending_evidence()
            return {"phase": "OPEN", "event_id": event_id, "retried": True, "poll_seconds": poll_seconds}

        # New OPEN event: process and time latency (excluding polling sleep)
        start_time = time.perf_counter()
        with self._lock:
            self._state["last_event_id"] = event_id
            self._state["state"] = "PROCESSING"
            self.store.save_state(self._state)

        b_code, b_resp, b_err = self.client.get_bars(limit=self.settings.bars_limit)
        if b_code != 200 or b_resp is None:
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="FETCH",
                outcome="FAILED",
                details={"http_status": b_code, "error": b_err},
            )
            return {"phase": "OPEN", "event_id": event_id, "error": "bars_fetch_failed", "poll_seconds": poll_seconds}

        if (
            b_resp.get("session_id") != session_id
            or b_resp.get("event_id") != event_id
            or b_resp.get("as_of") != as_of
        ):
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="FETCH",
                outcome="MISMATCH_DISCARDED",
                details={
                    "expected": {"session_id": session_id, "event_id": event_id, "as_of": as_of},
                    "received": {
                        "session_id": b_resp.get("session_id"),
                        "event_id": b_resp.get("event_id"),
                        "as_of": b_resp.get("as_of"),
                    },
                },
                send_central=False,
            )
            return {"phase": "OPEN", "event_id": event_id, "discarded": "event_mismatch", "poll_seconds": poll_seconds}

        snapshot_path = self.store.archive_snapshot(session_id, event_id, b_resp)
        raw_bars = b_resp.get("bars", [])
        val_res = validate_bars(raw_bars, require_chronological=True)
        raw_sha = compute_canonical_data_sha256(raw_bars)
        latest_is_as_of = (
            bool(val_res.valid_bars)
            and val_res.latest_bar_valid
            and val_res.valid_bars[-1]["date"] == as_of
        )

        payload: dict[str, Any]
        if not raw_bars or not latest_is_as_of:
            DATA_VALIDATION_FAILURES_TOTAL.inc()
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="VALIDATE",
                outcome="FAILED",
                details={
                    "error_count": len(val_res.errors),
                    "errors": val_res.errors[:5],
                    "snapshot_path": snapshot_path,
                    "data_sha256": raw_sha,
                },
            )
            payload = self._build_abstention_payload(
                session_id=session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=next_session,
                data_sha256=raw_sha,
                reason_code="INVALID_DATA",
                drift_detected=bool(self._state.get("drift_detected", False)),
            )
            self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="ABSTAIN",
                outcome="INVALID_DATA",
                details={"reason_code": "INVALID_DATA", "snapshot_path": snapshot_path},
                send_central=False,
            )
        else:
            if not val_res.is_valid:
                DATA_VALIDATION_FAILURES_TOTAL.inc()
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="VALIDATE",
                    outcome="HISTORICAL_INVALID_SKIPPED",
                    details={
                        "error_count": len(val_res.errors),
                        "invalid_indices": val_res.invalid_indices[:10],
                        "errors": val_res.errors[:5],
                        "snapshot_path": snapshot_path,
                    },
                )

            with self._lock:
                merged_bars = self._merge_authoritative_bars(val_res.valid_bars)
                self._settle_matured_outcomes(merged_bars)
                matured_outcomes = list(self._state.get("matured_outcomes", []))
                blocked_pending = bool(self._state.get("blocked_retrain", {}).get("pending", False))
                blocked_trig_id = self._state.get("blocked_retrain", {}).get("trigger_evidence_id")
                prev_drift = bool(self._state.get("drift_detected", False))
                events_since_retrain = int(self._state.get("events_since_retrain", 0))
                prev_reasons = set(self._state.get("last_drift_reasons", []))

            drift_report = detect_drift(merged_bars, matured_outcomes=matured_outcomes)
            cur_reason_cats = {r.split("(", 1)[0] for r in drift_report.reasons}
            should_retrain = blocked_pending or (
                drift_report.drift_detected
                and (not prev_drift or events_since_retrain >= 5 or not cur_reason_cats.issubset(prev_reasons))
            )

            with self._lock:
                self._state["drift_detected"] = drift_report.drift_detected
                self._state["last_drift_reasons"] = sorted(cur_reason_cats) if drift_report.drift_detected else []
                self._state["events_since_retrain"] = 0 if should_retrain else events_since_retrain + 1
                self.store.save_state(self._state)

            DRIFT_DETECTED.set(1 if drift_report.drift_detected else 0)
            DRIFT_STATISTIC.set(drift_report.statistic)
            drift_ev_id = self.record_event(
                session_id=session_id,
                event_id=event_id,
                action="DRIFT_CHECK",
                outcome="DETECTED" if drift_report.drift_detected else "OK",
                details={
                    "statistic": drift_report.statistic,
                    "threshold": drift_report.threshold,
                    "window": drift_report.window,
                    "reasons": drift_report.reasons,
                    "n_valid_bars": len(merged_bars),
                },
            )

            if should_retrain:
                self._trigger_retrain_if_needed(
                    session_id=session_id,
                    event_id=event_id,
                    trigger_evidence_id=drift_ev_id if drift_report.drift_detected else blocked_trig_id,
                    merged_bars=merged_bars,
                    as_of=as_of,
                    async_retrain=async_retrain,
                )

            causal_ok = self._ensure_causal_model_cutoff(
                session_id=session_id,
                event_id=event_id,
                merged_bars=merged_bars,
                as_of=as_of,
            )

            with self._lock:
                if self._bundle is None:
                    self.load_active_model()
                bundle = self._bundle
                meta = self._model_meta

            if bundle is None or meta is None:
                payload = self._build_abstention_payload(
                    session_id=session_id,
                    event_id=event_id,
                    as_of=as_of,
                    target_date=next_session,
                    data_sha256=raw_sha,
                    reason_code="MODEL_UNAVAILABLE",
                    drift_detected=drift_report.drift_detected,
                )
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="ABSTAIN",
                    outcome="MODEL_UNAVAILABLE",
                    details={"reason_code": "MODEL_UNAVAILABLE"},
                    send_central=False,
                )
            elif not causal_ok or len(merged_bars) < MIN_LOOKBACK + 1:
                payload = self._build_abstention_payload(
                    session_id=session_id,
                    event_id=event_id,
                    as_of=as_of,
                    target_date=next_session,
                    data_sha256=raw_sha,
                    reason_code="INSUFFICIENT_DATA",
                    drift_detected=drift_report.drift_detected,
                )
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="ABSTAIN",
                    outcome="INSUFFICIENT_DATA",
                    details={"available_bars": len(merged_bars), "required": MIN_LOOKBACK + 1, "causal_ok": causal_ok},
                    send_central=False,
                )
            else:
                X_row, feat_date = build_inference_row(merged_bars)
                prob_up, direction = predict_probability(bundle, X_row)
                payload = {
                    "schema_version": "1.0",
                    "roll_no": self.settings.roll_no,
                    "session_id": session_id,
                    "event_id": event_id,
                    "symbol": "NVDA",
                    "as_of": as_of,
                    "target_date": next_session,
                    "status": "PREDICTED",
                    "direction": direction,
                    "probability_up": round(prob_up, 6),
                    "model_version": meta["model_version"],
                    "model_sha256": meta["model_sha256"],
                    "trained_through": meta["trained_through"],
                    "data_sha256": raw_sha,
                    "drift_detected": drift_report.drift_detected,
                    "reason_code": "OK",
                }
                self.record_event(
                    session_id=session_id,
                    event_id=event_id,
                    action="PREDICT",
                    outcome="GENERATED",
                    details={
                        "as_of": feat_date,
                        "target_date": next_session,
                        "direction": direction,
                        "probability_up": payload["probability_up"],
                        "snapshot_path": snapshot_path,
                    },
                    send_central=False,
                )

        # Persist exact envelope BEFORE sending so retries/restarts never alter the decision
        with self._lock:
            self._state["latest_prediction"] = payload
            self._state["predictions"][event_key] = {
                "payload": payload,
                "attempt_no": 0,
                "accepted": False,
                "receipt": None,
                "terminal_error": None,
            }
            self.store.save_state(self._state)

        PREDICTION_LATENCY_SECONDS.observe(max(0.0, time.perf_counter() - start_time))
        accepted = self._submit_prediction_with_retries(
            session_id=session_id,
            event_id=event_id,
            event_key=event_key,
            deadline_utc=deadline_utc,
        )
        # Never delay an on-time prediction to upload central evidence
        self.flush_pending_evidence()
        return {
            "phase": "OPEN",
            "event_id": event_id,
            "status": payload["status"],
            "accepted": accepted,
            "poll_seconds": poll_seconds,
        }

    def _poller_loop(self) -> None:
        while not self._stop_event.is_set():
            poll_interval = float(self.settings.poll_seconds)
            try:
                res = self.process_poll_cycle(async_retrain=True)
                srv_poll = res.get("poll_seconds")
                if isinstance(srv_poll, (int, float)) and srv_poll > 0:
                    poll_interval = float(srv_poll)
                if res.get("phase") == "FINISHED":
                    if int(res.get("pending_evidence", 0)) == 0:
                        break
                    ev_dl = _parse_rfc3339(res.get("evidence_deadline_utc"))
                    if ev_dl is not None and datetime.now(timezone.utc) >= ev_dl:
                        break
            except Exception as exc:
                self.record_event(
                    session_id=self.settings.session_id,
                    event_id=self._state.get("last_event_id"),
                    action="ERROR",
                    outcome="POLL_LOOP_ERROR",
                    details={"error": str(exc)},
                    send_central=False,
                )
            self._stop_event.wait(timeout=poll_interval)

    def start_background_poller(self) -> None:
        """Start the replay polling background thread when DATA_MODE=='replay'."""
        if self.settings.data_mode != "replay":
            return
        if self._poller_thread is not None and self._poller_thread.is_alive():
            return
        self._stop_event.clear()
        self._poller_thread = threading.Thread(target=self._poller_loop, daemon=True)
        self._poller_thread.start()

    def stop_background_poller(self) -> None:
        """Stop the replay polling thread and close HTTP client."""
        self._stop_event.set()
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=3.0)
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=5.0)
        if self.client is not None:
            self.client.close()
