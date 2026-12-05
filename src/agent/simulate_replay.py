"""Run a deterministic local mock-replay simulation and export sanitized evidence."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np

from src.agent.agent import AgentService
from src.agent.client import MarketAPIClient
from src.config import Settings
from src.ml.registry import ModelRegistry
from src.ml.train import train_and_evaluate


def _gen_bars(n: int, *, start_date: date, volatility: float, base_volume: int, drift: float, seed: int) -> list[dict]:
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
        bars.append({"date": d.isoformat(), "open": open_p, "high": high_p, "low": low_p, "close": close_p, "volume": vol})
        price = close_p
        d += timedelta(days=1)
    return bars


def run_simulation(output_dir: str | Path) -> dict:
    """Simulate WAITING -> OPEN -> 503 retry -> INVALID_DATA -> drift PROMOTE -> FINISHED."""
    out_dir = Path(output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        model_dir = tmp_path / "models"
        mlflow_db = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
        init_bars = _gen_bars(140, start_date=date(2024, 1, 2), volatility=0.01, base_volume=100_000_000, drift=0.001, seed=10)
        train_and_evaluate(
            bars=init_bars,
            model_family="logreg",
            model_version="nvda-sim-v1",
            model_dir=model_dir,
            tracking_uri=mlflow_db,
            evidence_dir=out_dir,
            trigger="sim_init",
        )
        reg = ModelRegistry(model_dir)
        active = reg.get_active_metadata()
        assert active is not None
        active["validation_metrics"]["brier_score"] = 0.264
        active["trained_through"] = "2024-06-01"
        (model_dir / "active_model.json").write_text(json.dumps(active), encoding="utf-8")

        state_srv = {
            "session": {
                "session_id": "sim-replay-01",
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "WAITING",
                "as_of": None,
                "next_session": None,
                "event_id": None,
                "deadline_utc": None,
                "poll_seconds": 5,
            },
            "bars": {"session_id": "sim-replay-01", "event_id": None, "as_of": None, "bars": []},
            "preds": {},
            "evs": {},
            "fail_503": 1,
        }

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/session":
                return httpx.Response(200, json=state_srv["session"])
            if req.url.path == "/v1/bars":
                return httpx.Response(200, json=state_srv["bars"])
            if req.url.path == "/v1/predictions":
                if state_srv["fail_503"] > 0:
                    state_srv["fail_503"] -= 1
                    return httpx.Response(503, json={"error_code": "TEMP", "message": "Retry"})
                body = json.loads(req.content.decode("utf-8"))
                key = (body["session_id"], body["roll_no"], body["event_id"])
                if key in state_srv["preds"]:
                    return httpx.Response(200, json=state_srv["preds"][key]["receipt"])
                rcpt = {"receipt_id": f"sim-rcpt-{len(state_srv['preds'])+1:03d}", "accepted_at": "2026-12-05T10:00:00Z", "status": "ACCEPTED"}
                state_srv["preds"][key] = {"payload": body, "receipt": rcpt}
                return httpx.Response(201, json=rcpt)
            if req.url.path == "/v1/agent-events":
                body = json.loads(req.content.decode("utf-8"))
                key = (body["session_id"], body["roll_no"], body["evidence_id"])
                if key in state_srv["evs"]:
                    return httpx.Response(200, json=state_srv["evs"][key])
                rcpt = {"receipt_id": f"sim-ev-{len(state_srv['evs'])+1:03d}", "accepted_at": "2026-12-05T10:00:01Z", "status": "ACCEPTED"}
                state_srv["evs"][key] = rcpt
                return httpx.Response(201, json=rcpt)
            return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "404"})

        cfg = Settings(
            roll_no="23I-0500",
            data_mode="replay",
            dataset_path="data/nvda.csv",
            market_api_url="https://mock.local",
            market_api_token="sim-only-nonsecret",
            session_id="sim-replay-01",
            poll_seconds=5,
            bars_limit=750,
            evidence_path=str(out_dir),
            slack_webhook_url="",
            model_dir=str(model_dir),
            mlflow_tracking_uri=mlflow_db,
        )
        client = MarketAPIClient("https://mock.local", "sim-only-nonsecret", transport=httpx.MockTransport(handler))
        agent = AgentService(settings=cfg, client=client)
        agent.load_active_model()

        from src.data.ingestion import load_csv_to_bars

        all_bars = [dict(b) for b in load_csv_to_bars("data/nvda.csv")]
        for b in all_bars[-20:]:
            b["volume"] = int(b["volume"]) * 3

        # 1. WAITING
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": None, "as_of": None, "bars": all_bars[:1200]}
        agent.process_poll_cycle(async_retrain=False)

        # 2. Clean OPEN with transient 503 retry
        state_srv["session"].update({"phase": "OPEN", "as_of": all_bars[1205]["date"], "next_session": all_bars[1206]["date"], "event_id": "sim-evt-01", "deadline_utc": "2099-01-01T00:00:00Z"})
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": "sim-evt-01", "as_of": all_bars[1205]["date"], "bars": all_bars[:1206]}
        agent.process_poll_cycle(async_retrain=False)

        # 3. Malformed bar -> INVALID_DATA abstention
        bad_bar = dict(all_bars[1206], close=None)
        state_srv["session"].update({"as_of": all_bars[1206]["date"], "next_session": all_bars[1207]["date"], "event_id": "sim-evt-02"})
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": "sim-evt-02", "as_of": all_bars[1206]["date"], "bars": all_bars[:1206] + [bad_bar]}
        agent.process_poll_cycle(async_retrain=False)

        # 4. Drift shift -> DRIFT_CHECK DETECTED -> RETRAIN -> PROMOTE
        state_srv["session"].update({"as_of": all_bars[-3]["date"], "next_session": all_bars[-2]["date"], "event_id": "sim-evt-03"})
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": "sim-evt-03", "as_of": all_bars[-3]["date"], "bars": all_bars[:-2]}
        agent.process_poll_cycle(async_retrain=False)

        # 5. Strong incumbent gate simulation -> REJECT fallback on subsequent drift event
        cur_active = reg.get_active_metadata()
        assert cur_active is not None
        cur_active["validation_metrics"]["brier_score"] = 0.05
        cur_active["trained_through"] = all_bars[-2]["date"]
        (model_dir / "active_model.json").write_text(json.dumps(cur_active), encoding="utf-8")
        agent.load_active_model()

        state_srv["session"].update({"as_of": all_bars[-2]["date"], "next_session": all_bars[-1]["date"], "event_id": "sim-evt-04"})
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": "sim-evt-04", "as_of": all_bars[-2]["date"], "bars": all_bars[:-1]}
        agent.process_poll_cycle(async_retrain=False)

        # 6. FINISHED settlement + evidence flush
        state_srv["session"].update({"phase": "FINISHED", "event_id": None, "next_session": None, "deadline_utc": None, "as_of": all_bars[-1]["date"]})
        state_srv["bars"] = {"session_id": "sim-replay-01", "event_id": None, "as_of": all_bars[-1]["date"], "bars": all_bars}
        fin = agent.process_poll_cycle(async_retrain=False)
        client.close()

        summary = {
            "session_id": "sim-replay-01",
            "accepted_predictions": len(state_srv["preds"]),
            "accepted_central_evidence": len(state_srv["evs"]),
            "pending_evidence": fin["pending_evidence"],
            "final_status": agent.get_status(),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        # Remove bulky state.json history copy while keeping clean JSONL traces + snapshots
        state_file = out_dir / "state.json"
        if state_file.exists():
            state_file.unlink()
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export local mock-replay simulation evidence.")
    parser.add_argument("--output-dir", default="evidence/dev_simulation")
    args = parser.parse_args()
    print(json.dumps(run_simulation(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
