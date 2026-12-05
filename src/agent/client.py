"""Authenticated HTTP client for the instructor market and evidence API."""

from __future__ import annotations

import json
from typing import Any

import httpx

MAX_EVIDENCE_BYTES: int = 65536


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        return val if val >= 0.0 else None
    except ValueError:
        return None


def _safe_json(resp: httpx.Response) -> dict[str, Any] | None:
    try:
        data = resp.json()
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


class MarketAPIClient:
    """HTTP client wrapping /v1/session, /v1/bars, /v1/predictions, and /v1/agent-events."""

    def __init__(
        self,
        base_url: str,
        token: str,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def get_session(self) -> tuple[int | None, dict[str, Any] | None, str | None]:
        """GET /v1/session."""
        try:
            resp = self._client.get("/v1/session")
            data = _safe_json(resp)
            if resp.status_code == 200 and data is not None:
                return 200, data, None
            return resp.status_code, data, resp.text
        except httpx.HTTPError as exc:
            return None, None, str(exc)

    def get_bars(self, limit: int = 750) -> tuple[int | None, dict[str, Any] | None, str | None]:
        """GET /v1/bars?limit=<limit>."""
        try:
            resp = self._client.get("/v1/bars", params={"limit": limit})
            data = _safe_json(resp)
            if resp.status_code == 200 and data is not None:
                return 200, data, None
            return resp.status_code, data, resp.text
        except httpx.HTTPError as exc:
            return None, None, str(exc)

    def submit_prediction(
        self, payload: dict[str, Any]
    ) -> tuple[int | None, dict[str, Any] | None, str | None, float | None]:
        """POST /v1/predictions with JSON payload."""
        try:
            resp = self._client.post(
                "/v1/predictions",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            data = _safe_json(resp)
            retry_after = _parse_retry_after(resp)
            if resp.status_code in (200, 201) and data is not None:
                return resp.status_code, data, None, retry_after
            return resp.status_code, data, resp.text, retry_after
        except httpx.HTTPError as exc:
            return None, None, str(exc), None

    def submit_agent_event(
        self, payload: dict[str, Any]
    ) -> tuple[int | None, dict[str, Any] | None, str | None, float | None]:
        """POST /v1/agent-events enforcing the 64 KiB payload size limit."""
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_EVIDENCE_BYTES:
            return 413, None, f"Evidence payload size {len(encoded)} exceeds {MAX_EVIDENCE_BYTES} bytes", None
        try:
            resp = self._client.post(
                "/v1/agent-events",
                content=encoded,
                headers={"Content-Type": "application/json"},
            )
            data = _safe_json(resp)
            retry_after = _parse_retry_after(resp)
            if resp.status_code in (200, 201) and data is not None:
                return resp.status_code, data, None, retry_after
            return resp.status_code, data, resp.text, retry_after
        except httpx.HTTPError as exc:
            return None, None, str(exc), None
