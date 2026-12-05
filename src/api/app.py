"""FastAPI application exposing student monitoring, readiness, prediction, and agent status endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent.agent import AgentService
from src.agent.client import MarketAPIClient
from src.config import Settings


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
