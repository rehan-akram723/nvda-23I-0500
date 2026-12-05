"""Integration and unit tests for student FastAPI endpoints, drift detection, replay agent, and evidence."""

from __future__ import annotations

import json
import shutil
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.agent.agent import AgentService
from src.agent.client import MarketAPIClient
from src.config import Settings
from src.ml.registry import ModelRegistry
from src.ml.train import train_and_evaluate
from src.monitoring.drift import detect_drift
from src.api.app import create_app


def _make_bars(
    n: int,
    *,
    start_date: date = date(2024, 1, 2),
    volatility: float = 0.012,
    base_volume: int = 100_000_000,
    drift: float = 0.001,
    seed: int = 7,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    bars: list[dict] = []
    price = 100.0
    d = start_date
    for _ in range(n):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        ret = float(rng.normal(drift, volatility))
        open_p = round(price, 4)
        close_p = max(1.0, round(open_p * (1.0 + ret), 4))
        spread = abs(close_p - open_p) + round(open_p * volatility * 0.5, 4)
        high_p = round(max(open_p, close_p) + spread * 0.25, 4)
        low_p = max(0.5, round(min(open_p, close_p) - spread * 0.25, 4))
        vol = int(max(1000, rng.normal(base_volume, base_volume * 0.1)))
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


class MockInstructorServer:
    """In-memory mock of the instructor v1 + v2 API contract for deterministic testing."""

    def __init__(self, expected_token: str = "secret-token") -> None:
        self.expected_token = expected_token
        self.session: dict = {
            "session_id": "mock-sess-01",
            "symbol": "NVDA",
            "mode": "REPLAY",
            "phase": "WAITING",
            "as_of": None,
            "next_session": None,
            "event_id": None,
            "deadline_utc": None,
            "poll_seconds": 5,
        }
        self.bars_payload: dict = {"session_id": "mock-sess-01", "event_id": None, "as_of": None, "bars": []}
        self.predictions: dict[tuple[str, str, str], dict] = {}
        self.evidence: dict[tuple[str, str, str], dict] = {}
        self.transient_503_remaining: int = 0
        self.prediction_posts: int = 0
        self.evidence_posts: int = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != f"Bearer {self.expected_token}":
            return httpx.Response(401, json={"error_code": "UNAUTHORIZED", "message": "Invalid token"})

        if request.method == "GET" and request.url.path == "/v1/session":
            return httpx.Response(200, json=self.session)

        if request.method == "GET" and request.url.path == "/v1/bars":
            return httpx.Response(200, json=self.bars_payload)

        if request.method == "POST" and request.url.path == "/v1/predictions":
            self.prediction_posts += 1
            if self.transient_503_remaining > 0:
                self.transient_503_remaining -= 1
                return httpx.Response(503, json={"error_code": "TEMP_UNAVAILABLE", "message": "Retry"})
            body = json.loads(request.content.decode("utf-8"))
            key = (body["session_id"], body["roll_no"], body["event_id"])
            if key in self.predictions:
                existing = self.predictions[key]
                if existing["payload"] == body:
                    return httpx.Response(200, json=existing["receipt"])
                return httpx.Response(409, json={"error_code": "CONFLICT", "message": "Different payload"})
            receipt = {
                "receipt_id": f"rcpt-{len(self.predictions) + 1:04d}",
                "accepted_at": "2026-12-05T10:00:05Z",
                "status": "ACCEPTED",
            }
            self.predictions[key] = {"payload": body, "receipt": receipt}
            return httpx.Response(201, json=receipt)

        if request.method == "POST" and request.url.path == "/v1/agent-events":
            self.evidence_posts += 1
            if len(request.content) > 65536:
                return httpx.Response(413, json={"error_code": "TOO_LARGE", "message": "Exceeds 64 KiB"})
            body = json.loads(request.content.decode("utf-8"))
            req_keys = {
                "schema_version",
                "roll_no",
                "session_id",
                "event_id",
                "evidence_id",
                "timestamp_utc",
                "action",
                "outcome",
                "model_version",
                "details",
            }
            if set(body.keys()) != req_keys or not (1 <= len(body["evidence_id"]) <= 128):
                return httpx.Response(422, json={"error_code": "INVALID", "message": "Schema error"})
            key = (body["session_id"], body["roll_no"], body["evidence_id"])
            if key in self.evidence:
                existing = self.evidence[key]
                if existing["payload"] == body:
                    return httpx.Response(200, json=existing["receipt"])
                return httpx.Response(409, json={"error_code": "CONFLICT", "message": "Evidence conflict"})
            receipt = {
                "receipt_id": f"evrcpt-{len(self.evidence) + 1:04d}",
                "accepted_at": "2026-12-05T10:00:06Z",
                "status": "ACCEPTED",
            }
            self.evidence[key] = {"payload": body, "receipt": receipt}
            return httpx.Response(201, json=receipt)

        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Unknown endpoint"})


def _test_settings(tmp_path: Path, *, mode: str = "offline", model_dir: Path | None = None) -> Settings:
    return Settings(
        roll_no="23I-0500",
        data_mode=mode,
        dataset_path="data/nvda.csv",
        market_api_url="https://mock.local" if mode == "replay" else "",
        market_api_token="secret-token" if mode == "replay" else "",
        session_id="mock-sess-01" if mode == "replay" else "",
        poll_seconds=5,
        bars_limit=750,
        evidence_path=str(tmp_path / "evidence"),
        slack_webhook_url="",
        model_dir=str(model_dir or (tmp_path / "models")),
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )


def test_student_api_endpoints_ready_unready_and_metrics(tmp_path: Path) -> None:
    empty_model_dir = tmp_path / "empty_models"
    cfg = _test_settings(tmp_path, mode="offline", model_dir=empty_model_dir)
    app_unready = create_app(settings=cfg, auto_start_poller=False)
    with TestClient(app_unready) as tc:
        r_health = tc.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok", "roll_no": "23I-0500"}

        r_ready = tc.get("/ready")
        assert r_ready.status_code == 503
        assert r_ready.json()["ready"] is False

        r_latest = tc.get("/prediction/latest")
        assert r_latest.status_code == 404

        r_status = tc.get("/agent/status")
        assert r_status.status_code == 200
        assert set(r_status.json().keys()) == {
            "roll_no",
            "last_event_id",
            "state",
            "last_action",
            "model_version",
            "drift_detected",
            "last_receipt_id",
        }

        r_metrics = tc.get("/metrics")
        assert r_metrics.status_code == 200
        text = r_metrics.text
        for metric_name in (
            "nvda_predictions_total",
            "nvda_data_validation_failures_total",
            "nvda_drift_detected",
            "nvda_model_retrains_total",
            "nvda_prediction_latency_seconds",
            "nvda_submission_failures_total",
        ):
            assert metric_name in text

    # Copy active committed model so /ready returns 200
    ready_model_dir = tmp_path / "ready_models"
    shutil.copytree("artifacts/models", ready_model_dir)
    expected_mv = ModelRegistry(ready_model_dir).get_active_metadata()["model_version"]
    cfg_ready = _test_settings(tmp_path / "run2", mode="offline", model_dir=ready_model_dir)
    app_ready = create_app(settings=cfg_ready, auto_start_poller=False)
    with TestClient(app_ready) as tc:
        r_ready2 = tc.get("/ready")
        assert r_ready2.status_code == 200
        assert r_ready2.json()["ready"] is True
        assert r_ready2.json()["model_version"] == expected_mv


def test_drift_detector_distinguishes_shift_and_ignores_insufficient_history() -> None:
    calm = _make_bars(80, volatility=0.01, base_volume=100_000_000, seed=1)
    assert detect_drift(calm).drift_detected is False

    # Inject sudden 4x volatility and 3x volume regime shift in recent 20 bars
    shifted_tail = _make_bars(20, start_date=date(2024, 5, 1), volatility=0.05, base_volume=350_000_000, seed=2)
    report = detect_drift(calm + shifted_tail)
    assert report.drift_detected is True
    assert len(report.reasons) >= 1


def test_replay_agent_idempotence_retries_malformed_and_evidence(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    bars = _make_bars(80, seed=11)
    # 1. WAITING warm-up
    server.bars_payload = {"session_id": "mock-sess-01", "event_id": None, "as_of": None, "bars": bars[:75]}
    res_wait = agent.process_poll_cycle(async_retrain=False)
    assert res_wait["phase"] == "WAITING"

    # 2. Event mismatch between session and bars must be discarded safely
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": bars[75]["date"],
            "next_session": bars[76]["date"],
            "event_id": "evt-0001",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {"session_id": "mock-sess-01", "event_id": "evt-OLD", "as_of": bars[74]["date"], "bars": bars[:75]}
    res_mismatch = agent.process_poll_cycle(async_retrain=False)
    assert res_mismatch["discarded"] == "event_mismatch"
    assert server.prediction_posts == 0

    # 3. Clean OPEN event with transient 503 then 201 retry (must preserve identical payload)
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-0001",
        "as_of": bars[75]["date"],
        "bars": bars[:76],
    }
    server.transient_503_remaining = 1
    res_open = agent.process_poll_cycle(async_retrain=False)
    assert res_open["status"] == "PREDICTED"
    assert res_open["accepted"] is True
    assert server.prediction_posts == 2

    # 4. Duplicate poll of same event must NOT make another decision
    res_dup = agent.process_poll_cycle(async_retrain=False)
    assert res_dup["skipped"] == "already_accepted"
    assert server.prediction_posts == 2

    # 5. Malformed bar triggers INVALID_DATA abstention & preserves raw snapshot without setting drift
    bad_bar = dict(bars[76], close=None)
    server.session.update({"as_of": bars[76]["date"], "next_session": bars[77]["date"], "event_id": "evt-0002"})
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-0002",
        "as_of": bars[76]["date"],
        "bars": bars[:76] + [bad_bar],
    }
    res_bad = agent.process_poll_cycle(async_retrain=False)
    assert res_bad["status"] == "ABSTAINED"
    assert res_bad["accepted"] is True
    latest = agent.get_latest_prediction()
    assert latest is not None and latest["reason_code"] == "INVALID_DATA"
    assert agent.get_status()["drift_detected"] is False
    snap_path = tmp_path / "evidence" / "snapshots" / "mock-sess-01_evt-0002.json"
    assert snap_path.exists()

    # 6. FINISHED settles matured outcomes & flushes central evidence receipts
    server.session.update({"phase": "FINISHED", "event_id": None, "next_session": None, "deadline_utc": None, "as_of": bars[77]["date"]})
    server.bars_payload = {"session_id": "mock-sess-01", "event_id": None, "as_of": bars[77]["date"], "bars": bars[:78]}
    res_fin = agent.process_poll_cycle(async_retrain=False)
    assert res_fin["phase"] == "FINISHED"
    assert res_fin["pending_evidence"] == 0
    assert len(server.evidence) >= 2
    assert (tmp_path / "evidence" / "predictions.jsonl").exists()
    assert (tmp_path / "evidence" / "agent_events.jsonl").exists()
    assert (tmp_path / "evidence" / "agent_receipts.jsonl").exists()

    # Check predictions.jsonl logged both attempts for evt-0001 with identical payload
    pred_lines = [json.loads(line) for line in (tmp_path / "evidence" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    evt1_attempts = [p for p in pred_lines if p["event_id"] == "evt-0001"]
    assert len(evt1_attempts) == 2
    assert evt1_attempts[0]["http_status"] == 503
    assert evt1_attempts[1]["http_status"] == 201
    assert evt1_attempts[0]["payload"] == evt1_attempts[1]["payload"]
    client.close()


def test_drift_triggers_blocked_then_resumed_retrain_and_reject_fallback(tmp_path: Path) -> None:
    # Start with a pre-trained model on 150 bars
    init_bars = _make_bars(150, volatility=0.01, base_volume=100_000_000, seed=21)
    model_dir = tmp_path / "models"
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)
    train_and_evaluate(
        bars=init_bars,
        model_family="logreg",
        model_version="nvda-init-v1",
        model_dir=model_dir,
        tracking_uri=cfg.mlflow_tracking_uri,
        evidence_dir=cfg.evidence_path,
    )

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    # Part A: Blocked retrain when visible snapshot has < MIN_TRAINING_ROWS (80 < 120)
    short_calm = _make_bars(60, volatility=0.01, base_volume=100_000_000, seed=31)
    short_shift = _make_bars(20, start_date=date(2024, 4, 1), volatility=0.06, base_volume=400_000_000, seed=32)
    short_bars = short_calm + short_shift
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": short_bars[-2]["date"],
            "next_session": short_bars[-1]["date"],
            "event_id": "evt-block-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-block-1",
        "as_of": short_bars[-2]["date"],
        "bars": short_bars[:-1],
    }
    agent.process_poll_cycle(async_retrain=False)
    ev_lines = [json.loads(l) for l in (tmp_path / "evidence" / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["action"] == "RETRAIN_REQUESTED" and e["outcome"] == "BLOCKED_INSUFFICIENT_DATA" for e in ev_lines)

    # Part B: Once >= 120 bars arrive, blocked retrain automatically resumes and runs TRAIN + QUALITY_CHECK + PROMOTE/REJECT
    full_calm = _make_bars(130, volatility=0.01, base_volume=100_000_000, seed=41)
    full_shift = _make_bars(25, start_date=date(2024, 7, 15), volatility=0.06, base_volume=420_000_000, seed=42)
    full_bars = full_calm + full_shift
    # Reset agent history_bars to represent receiving full 155-bar window
    agent._state["history_bars"] = []
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": full_bars[-2]["date"],
            "next_session": full_bars[-1]["date"],
            "event_id": "evt-resume-2",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-resume-2",
        "as_of": full_bars[-2]["date"],
        "bars": full_bars[:-1],
    }
    agent.process_poll_cycle(async_retrain=False)
    ev_lines2 = [json.loads(l) for l in (tmp_path / "evidence" / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()]
    actions = {e["action"] for e in ev_lines2}
    assert {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"} <= actions
    assert "PROMOTE" in actions or "REJECT" in actions

    # Verify active model remains valid and loadable regardless of promote/reject outcome
    reg = ModelRegistry(model_dir)
    _, active_meta = reg.load_active_bundle()
    assert active_meta["model_version"]
    client.close()


def _make_learnable_drift_bars() -> list[dict]:
    """Load real NVDA bars and apply a clean 3x volume regime shift on the recent 20 bars."""
    from src.data.ingestion import load_csv_to_bars

    bars = [dict(b) for b in load_csv_to_bars("data/nvda.csv")]
    for b in bars[-20:]:
        b["volume"] = int(b["volume"]) * 3
    return bars


def test_autonomous_retrain_promotes_and_hot_reloads(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)

    # Mark incumbent's out-of-sample validation Brier slightly high so improved retrain promotes
    reg = ModelRegistry(model_dir)
    active = reg.get_active_metadata()
    assert active is not None
    active["validation_metrics"]["brier_score"] = 0.264
    active["trained_through"] = "2018-02-06"
    (model_dir / "active_model.json").write_text(json.dumps(active), encoding="utf-8")

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    full_bars = _make_learnable_drift_bars()
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": full_bars[-2]["date"],
            "next_session": full_bars[-1]["date"],
            "event_id": "evt-promote-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-promote-1",
        "as_of": full_bars[-2]["date"],
        "bars": full_bars[:-1],
    }
    agent.process_poll_cycle(async_retrain=False)
    ev_lines = [json.loads(l) for l in (tmp_path / "evidence" / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["action"] == "PROMOTE" for e in ev_lines), f"Events: {ev_lines}"
    assert agent.get_status()["model_version"].startswith("nvda-retrain-")
    client.close()


def test_autonomous_retrain_rejects_and_keeps_incumbent(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)

    # Set strong incumbent validation Brier=0.05 so candidate fails incumbent gate
    reg = ModelRegistry(model_dir)
    active = reg.get_active_metadata()
    assert active is not None
    incumbent_mv = active["model_version"]
    active["validation_metrics"]["brier_score"] = 0.05
    active["trained_through"] = "2018-02-06"
    (model_dir / "active_model.json").write_text(json.dumps(active), encoding="utf-8")

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    full_bars = _make_learnable_drift_bars()
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": full_bars[-2]["date"],
            "next_session": full_bars[-1]["date"],
            "event_id": "evt-reject-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-reject-1",
        "as_of": full_bars[-2]["date"],
        "bars": full_bars[:-1],
    }
    agent.process_poll_cycle(async_retrain=False)
    ev_lines = [json.loads(l) for l in (tmp_path / "evidence" / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["action"] == "REJECT" for e in ev_lines), f"Events: {ev_lines}"
    assert agent.get_status()["model_version"] == incumbent_mv
    client.close()


def test_restart_persistence_preserves_receipt_and_prevents_duplicate(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)
    bars = _make_bars(80, seed=71)

    server = MockInstructorServer()
    client1 = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent1 = AgentService(settings=cfg, client=client1)
    agent1.load_active_model()
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": bars[75]["date"],
            "next_session": bars[76]["date"],
            "event_id": "evt-restart-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-restart-1",
        "as_of": bars[75]["date"],
        "bars": bars[:76],
    }
    res1 = agent1.process_poll_cycle(async_retrain=False)
    assert res1["accepted"] is True
    receipt_id = agent1.get_status()["last_receipt_id"]
    assert receipt_id is not None
    client1.close()

    # Simulate container restart with new AgentService loading persisted state.json
    client2 = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent2 = AgentService(settings=cfg, client=client2)
    agent2.load_active_model()
    assert agent2.get_status()["last_receipt_id"] == receipt_id
    assert agent2.get_latest_prediction()["event_id"] == "evt-restart-1"
    res2 = agent2.process_poll_cycle(async_retrain=False)
    assert res2["skipped"] == "already_accepted"
    assert server.prediction_posts == 1
    client2.close()


def test_unrepaired_historical_bad_bar_does_not_brick_next_clean_event(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)
    bars = _make_bars(80, seed=81)

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    # Event 1: latest bar as_of has close=None -> must abstain INVALID_DATA
    bad_bar = dict(bars[75], close=None)
    server.session.update(
        {
            "phase": "OPEN",
            "as_of": bars[75]["date"],
            "next_session": bars[76]["date"],
            "event_id": "evt-bad-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-bad-1",
        "as_of": bars[75]["date"],
        "bars": bars[:75] + [bad_bar],
    }
    res1 = agent.process_poll_cycle(async_retrain=False)
    assert res1["status"] == "ABSTAINED"
    assert agent.get_latest_prediction()["reason_code"] == "INVALID_DATA"

    # Event 2: server did NOT repair bars[75], but bars[76] (as_of) is clean -> must PREDICT cleanly!
    server.session.update(
        {
            "as_of": bars[76]["date"],
            "next_session": bars[77]["date"],
            "event_id": "evt-clean-2",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-clean-2",
        "as_of": bars[76]["date"],
        "bars": bars[:75] + [bad_bar, bars[76]],
    }
    res2 = agent.process_poll_cycle(async_retrain=False)
    assert res2["status"] == "PREDICTED"
    assert res2["accepted"] is True
    client.close()


def test_earlier_replay_date_auto_realigns_trained_through_cutoff(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    # Committed model has trained_through == 2018-02-07
    cfg = _test_settings(tmp_path, mode="replay", model_dir=model_dir)
    bars = _make_bars(150, start_date=date(2016, 1, 4), seed=91)
    assert bars[-2]["date"] < "2018-02-07"

    server = MockInstructorServer()
    client = MarketAPIClient("https://mock.local", "secret-token", transport=httpx.MockTransport(server.handler))
    agent = AgentService(settings=cfg, client=client)
    agent.load_active_model()

    server.session.update(
        {
            "phase": "OPEN",
            "as_of": bars[-2]["date"],
            "next_session": bars[-1]["date"],
            "event_id": "evt-causal-1",
            "deadline_utc": "2099-01-01T00:00:00Z",
        }
    )
    server.bars_payload = {
        "session_id": "mock-sess-01",
        "event_id": "evt-causal-1",
        "as_of": bars[-2]["date"],
        "bars": bars[:-1],
    }
    res = agent.process_poll_cycle(async_retrain=False)
    assert res["status"] == "PREDICTED"
    assert res["accepted"] is True
    latest = agent.get_latest_prediction()
    assert latest is not None
    assert latest["trained_through"] <= bars[-2]["date"]
    client.close()


def test_ui_popup_and_runtime_market_api_reconfiguration(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    shutil.copytree("artifacts/models", model_dir)
    cfg = _test_settings(tmp_path, mode="offline", model_dir=model_dir)
    app = create_app(settings=cfg, auto_start_poller=False)

    with TestClient(app) as tc:
        r_ui = tc.get("/")
        assert r_ui.status_code == 200
        assert "api-url-modal" in r_ui.text
        assert "/config/market-api" in r_ui.text

        r_bad = tc.post("/config/market-api", json={"market_api_url": "ftp://bad.example.com"})
        assert r_bad.status_code == 422

        r_ok = tc.post(
            "/config/market-api",
            json={
                "market_api_url": "http://127.0.0.1:9000/v1/",
                "market_api_token": "tok-123",
                "session_id": "live-01",
                "poll_seconds": 5,
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["market_api_url"] == "http://127.0.0.1:9000"
        assert body["data_mode"] == "replay"
        assert body["session_id"] == "live-01"
        assert body["token_configured"] is True
        assert "tok-123" not in r_ok.text
        assert app.state.agent.client is not None
        assert app.state.agent.client.base_url == "http://127.0.0.1:9000"

        r_get = tc.get("/config/market-api")
        assert r_get.status_code == 200
        assert r_get.json()["market_api_url"] == "http://127.0.0.1:9000"
        assert "tok-123" not in r_get.text
