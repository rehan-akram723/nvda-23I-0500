"""Application configuration loaded from environment variables with frozen policy constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Frozen assessment policy constants (cannot be overridden by runtime env during replay)
MIN_TRAINING_ROWS: int = 120
BASELINE_WINDOW: int = 60


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for offline and replay modes."""

    roll_no: str
    data_mode: str
    dataset_path: str
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: str
    slack_webhook_url: str
    model_dir: str
    mlflow_tracking_uri: str

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "Settings":
        """Load configuration from environment variables (and optional .env file)."""
        if load_env_file:
            load_dotenv(override=False)

        data_mode = os.getenv("DATA_MODE", "offline").strip().lower()
        if data_mode not in {"offline", "replay"}:
            raise ValueError(f"Invalid DATA_MODE '{data_mode}'; expected 'offline' or 'replay'.")

        poll_seconds = int(os.getenv("POLL_SECONDS", "5").strip() or "5")
        if poll_seconds <= 0:
            raise ValueError(f"POLL_SECONDS must be positive, got {poll_seconds}.")

        bars_limit = int(os.getenv("BARS_LIMIT", "750").strip() or "750")
        if not (1 <= bars_limit <= 1500):
            raise ValueError(f"BARS_LIMIT must be in [1, 1500], got {bars_limit}.")

        return cls(
            roll_no=os.getenv("ROLL_NO", "").strip(),
            data_mode=data_mode,
            dataset_path=os.getenv("DATASET_PATH", "data/nvda.csv").strip(),
            market_api_url=os.getenv("MARKET_API_URL", "").strip().rstrip("/"),
            market_api_token=os.getenv("MARKET_API_TOKEN", "").strip(),
            session_id=os.getenv("SESSION_ID", "").strip(),
            poll_seconds=poll_seconds,
            bars_limit=bars_limit,
            evidence_path=os.getenv("EVIDENCE_PATH", "evidence").strip(),
            slack_webhook_url=os.getenv("SLACK_WEBHOOK_URL", "").strip(),
            model_dir=os.getenv("MODEL_DIR", "artifacts/models").strip(),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///artifacts/mlflow.db").strip(),
        )

    def validate_for_mode(self) -> None:
        """Validate required credentials and identifiers for the configured DATA_MODE."""
        if self.data_mode == "offline":
            return
        missing = [
            name
            for name, val in (
                ("ROLL_NO", self.roll_no),
                ("MARKET_API_URL", self.market_api_url),
                ("MARKET_API_TOKEN", self.market_api_token),
                ("SESSION_ID", self.session_id),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                f"DATA_MODE='replay' requires non-empty environment variables: {', '.join(missing)}"
            )
