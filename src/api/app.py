"""FastAPI application exposing student monitoring, readiness, prediction, and agent status endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent.agent import AgentService
from src.agent.client import MarketAPIClient
from src.config import Settings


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
