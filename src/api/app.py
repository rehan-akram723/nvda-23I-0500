"""FastAPI application exposing student monitoring, readiness, prediction, and agent status endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from src.agent.agent import AgentService
from src.agent.client import MarketAPIClient
from src.config import Settings


class MarketAPIConfigRequest(BaseModel):
    """Payload to set or update the upstream market API base URL at runtime."""

    market_api_url: str
    market_api_token: str | None = None
    session_id: str | None = None
    poll_seconds: int | None = None


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>NVDA Market Intelligence (23I-0500)</title>
  <style>
    :root { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #e2e8f0; }
    body { margin: 0; padding: 24px; max-width: 900px; margin-inline: auto; }
    .header { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 20px; }
    .btn { background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 10px 16px; cursor: pointer; font-weight: 600; }
    .btn:hover { background: #1d4ed8; }
    .btn-secondary { background: #334155; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
    .kv { font-size: 13px; color: #94a3b8; }
    .kv strong { display: block; color: #f8fafc; font-size: 15px; margin-top: 4px; word-break: break-all; }
    pre { background: #020617; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; }
    .modal-backdrop { position: fixed; inset: 0; background: rgba(2, 6, 23, 0.78); display: flex; align-items: center; justify-content: center; padding: 16px; z-index: 50; }
    .hidden { display: none; }
    .modal { background: #1e293b; border: 1px solid #475569; border-radius: 14px; padding: 22px; width: 100%; max-width: 460px; box-shadow: 0 20px 50px rgba(0,0,0,0.5); }
    .modal h2 { margin: 0 0 8px; font-size: 19px; }
    .modal p { margin: 0 0 16px; color: #cbd5e1; font-size: 14px; line-height: 1.4; }
    label { display: block; font-size: 13px; color: #cbd5e1; margin-bottom: 10px; }
    input { width: 100%; box-sizing: border-box; margin-top: 4px; padding: 9px 11px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
    .modal-actions { display: flex; justify-content: flex-end; gap: 10px; margin-top: 14px; }
    .err { color: #fca5a5; font-size: 13px; margin-top: 6px; min-height: 18px; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1 style="margin:0;font-size:22px;">NVDA Market Intelligence</h1>
      <div style="color:#94a3b8;font-size:13px;">Roll No: 23I-0500 &bull; Automated Replay &amp; Monitoring Service</div>
    </div>
    <button class="btn" id="open-modal-btn" type="button">Configure API URL</button>
  </div>

  <div class="card grid">
    <div class="kv">Active API Base URL<strong id="cfg-url">-</strong></div>
    <div class="kv">Mode<strong id="cfg-mode">-</strong></div>
    <div class="kv">Agent State<strong id="agent-state">-</strong></div>
    <div class="kv">Model Version<strong id="model-ver">-</strong></div>
  </div>

  <div class="card">
    <div style="font-weight:600;margin-bottom:8px;">Agent Status &amp; Latest Prediction</div>
    <pre id="status-json">Loading...</pre>
  </div>

  <div id="api-url-modal" class="modal-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="modal-title">
    <div class="modal">
      <h2 id="modal-title">Connect Market API Server</h2>
      <p>Enter the base URL of your Market API server (local or remote). All requests will use this URL.</p>
      <form id="api-url-form">
        <label>API Server Base URL *
          <input id="api-url-input" type="url" required placeholder="https://api.example.com or http://localhost:9000" />
        </label>
        <label>Session ID (optional)
          <input id="session-id-input" type="text" placeholder="e.g. live-session-01" />
        </label>
        <label>Bearer Token (optional if set in .env)
          <input id="token-input" type="password" placeholder="Leave blank to keep existing token" />
        </label>
        <label>Poll Interval (seconds)
          <input id="poll-seconds-input" type="number" min="1" value="5" />
        </label>
        <div id="modal-error" class="err"></div>
        <div class="modal-actions">
          <button type="button" class="btn btn-secondary" id="close-modal-btn">Cancel</button>
          <button type="submit" class="btn">Save &amp; Connect</button>
        </div>
      </form>
    </div>
  </div>

  <script>
    const modal = document.getElementById("api-url-modal");
    const urlInput = document.getElementById("api-url-input");
    const sessInput = document.getElementById("session-id-input");
    const tokInput = document.getElementById("token-input");
    const pollInput = document.getElementById("poll-seconds-input");
    const errBox = document.getElementById("modal-error");

    function openModal() { errBox.textContent = ""; modal.classList.remove("hidden"); urlInput.focus(); }
    function closeModal() { modal.classList.add("hidden"); }

    document.getElementById("open-modal-btn").addEventListener("click", openModal);
    document.getElementById("close-modal-btn").addEventListener("click", closeModal);

    async function refreshState() {
      const [cfgRes, stRes] = await Promise.all([fetch("/config/market-api"), fetch("/agent/status")]);
      const cfg = await cfgRes.json();
      const st = await stRes.json();
      let latest = null;
      const latRes = await fetch("/prediction/latest");
      if (latRes.ok) latest = await latRes.json();

      document.getElementById("cfg-url").textContent = cfg.market_api_url || "(not configured)";
      document.getElementById("cfg-mode").textContent = cfg.data_mode;
      document.getElementById("agent-state").textContent = st.state || "-";
      document.getElementById("model-ver").textContent = st.model_version || "-";
      if (!urlInput.value && cfg.market_api_url) urlInput.value = cfg.market_api_url;
      if (!sessInput.value && cfg.session_id) sessInput.value = cfg.session_id;
      if (cfg.poll_seconds) pollInput.value = cfg.poll_seconds;

      document.getElementById("status-json").textContent = JSON.stringify({ config: cfg, agent: st, latest_prediction: latest }, null, 2);
      return cfg;
    }

    document.getElementById("api-url-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.textContent = "";
      const body = {
        market_api_url: urlInput.value.trim(),
        session_id: sessInput.value.trim() || null,
        market_api_token: tokInput.value.trim() || null,
        poll_seconds: Number(pollInput.value) || 5
      };
      const res = await fetch("/config/market-api", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        errBox.textContent = err.detail || "Failed to update API URL";
        return;
      }
      sessionStorage.setItem("nvda_api_configured", "1");
      tokInput.value = "";
      closeModal();
      await refreshState();
    });

    (async () => {
      const cfg = await refreshState();
      if (!cfg.market_api_url || !sessionStorage.getItem("nvda_api_configured")) {
        openModal();
      }
      setInterval(refreshState, 5000);
    })();
  </script>
</body>
</html>
"""


def _bootstrap_seed_artifacts(cfg: Settings) -> None:
    """Seed initial committed model/manifest into fresh container volumes if not already present."""
    model_dir = Path(cfg.model_dir)
    seed_models = Path("/app/seed_models")
    if not (model_dir / "active_model.json").exists() and (seed_models / "active_model.json").exists():
        shutil.copytree(seed_models, model_dir, dirs_exist_ok=True)

    evidence_dir = Path(cfg.evidence_path)
    seed_manifest = Path("/app/seed_evidence/model_manifest.json")
    if not (evidence_dir / "model_manifest.json").exists() and seed_manifest.exists():
        evidence_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(seed_manifest, evidence_dir / "model_manifest.json")


def create_app(
    settings: Settings | None = None,
    client: MarketAPIClient | None = None,
    auto_start_poller: bool = True,
) -> FastAPI:
    """Create configured FastAPI app for offline or replay mode."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        cfg = settings or Settings.from_env()
        cfg.validate_for_mode()
        if settings is None:
            _bootstrap_seed_artifacts(cfg)
        api_client = client
        if api_client is None and cfg.data_mode == "replay":
            api_client = MarketAPIClient(base_url=cfg.market_api_url, token=cfg.market_api_token)
        service = AgentService(settings=cfg, client=api_client)
        service.load_active_model()
        app_instance.state.settings = cfg
        app_instance.state.agent = service
        if auto_start_poller and cfg.data_mode == "replay":
            service.start_background_poller()
        try:
            yield
        finally:
            service.stop_background_poller()

    app_instance = FastAPI(
        title="NVDA Market Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app_instance.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=_INDEX_HTML)

    @app_instance.get("/config/market-api")
    def get_market_api_config() -> dict:
        service: AgentService = app_instance.state.agent
        return service.get_connection_config()

    @app_instance.post("/config/market-api")
    def update_market_api_config(req: MarketAPIConfigRequest) -> dict:
        service: AgentService = app_instance.state.agent
        try:
            updated = service.reconfigure_market_api(
                market_api_url=req.market_api_url,
                market_api_token=req.market_api_token,
                session_id=req.session_id,
                poll_seconds=req.poll_seconds,
                auto_start=auto_start_poller,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        app_instance.state.settings = service.settings
        return updated

    @app_instance.get("/health")
    def health() -> dict[str, str]:
        cfg: Settings = app_instance.state.settings
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app_instance.get("/ready")
    def ready() -> JSONResponse:
        service: AgentService = app_instance.state.agent
        is_ready, model_version = service.is_ready()
        status_code = 200 if is_ready else 503
        return JSONResponse(
            status_code=status_code,
            content={"ready": is_ready, "model_version": model_version},
        )

    @app_instance.get("/prediction/latest")
    def latest_prediction() -> dict:
        service: AgentService = app_instance.state.agent
        latest = service.get_latest_prediction()
        if latest is None:
            raise HTTPException(status_code=404, detail="No prediction attempted yet")
        return latest

    @app_instance.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app_instance.get("/agent/status")
    def agent_status() -> dict:
        service: AgentService = app_instance.state.agent
        return service.get_status()

    return app_instance


app = create_app()
