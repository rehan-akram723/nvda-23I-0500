# NVDA Market Intelligence — Implementation Plan

## Assessment Overview
- **Duration:** 240 minutes (individual MLOps engineering challenge)
- **Target:** Self-operating NVDA next-session direction & probability service (`UP` / `DOWN`, `probability_up` in `[0, 1]`) deployed via Docker Compose with Prometheus/Grafana/Alertmanager-to-Slack monitoring, DVC, MLflow, GitHub Actions CI/CD, and autonomous replay agent.
- **Core Rule:** Zero future data leakage, strict adherence to Shared Integration Contract (v1 + v2 `/v1/agent-events`), config-only switch between `DATA_MODE=offline` and `DATA_MODE=replay`, no secrets in Git.

## Proposed 240-Minute Time Allocation & Phases

| Window | Phase | Key Deliverables |
|---|---|---|
| **0–25 min** | **Phase 1: Data Ingestion, Validation & DVC** | Ingestion & normalization supporting both 6-column `nvda.csv` and `all_stocks_5yr.csv` (`Name == "NVDA"`), strict OHLCV/date validation, canonical `data_sha256`, local DVC remote/cache with initial and changed snapshots. |
| **25–65 min** | **Phase 2: Leakage-Safe ML & MLflow** | Strictly causal feature engineering (lagged returns, rolling volatility/volume/range using `<= t`), chronological split/walk-forward CV, calibrated classifier (`probability_up` in `[0, 1]`), Brier/accuracy/balanced-accuracy evaluation vs 60-day causal baseline, MLflow tracking & model manifest/registry. |
| **65–115 min** | **Phase 3: FastAPI Service, Replay Listener & Autonomous Agent** | Required port-8000 endpoints (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`), background replay poller (`GET /v1/session`, `GET /v1/bars`), idempotent submission (`POST /v1/predictions`) & receipt store, central evidence (`POST /v1/agent-events`), persistent `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`. |
| **115–155 min** | **Phase 4: Drift/Bias Detection, Retraining & Quality Gate** | Statistical feature/data drift + matured-label error/bias detector (excluding malformed data from drift), automatic retrain trigger, blocked-retrain queuing when labeled rows are insufficient, candidate vs incumbent quality gate, automatic hot-reload promotion & fallback on rejection. |
| **155–190 min** | **Phase 5: Docker Compose & Monitoring Stack** | Multi-service `compose.yaml` (`app`, `prometheus`, `grafana`, `alertmanager`), persistent named volumes, provisioned Grafana dashboard (data quality, drift, submissions, latency, lifecycle), Alertmanager routing real alert to Slack + redacted delivery evidence. |
| **190–215 min** | **Phase 6: Testing & GitHub Actions CI/CD** | `pytest` suite (data quality, date/label leakage, prediction contract, duplicates/idempotency, promotion/fallback, mock replay server end-to-end), `Dockerfile`, `Makefile` + PowerShell helpers, GitHub Actions test/build + GHCR/Docker Hub versioned image push. |
| **215–240 min** | **Phase 7: Documentation, Evidence & Final Verification** | Individualized exercise in `challenge.md`, complete `prompts.jsonl` with verification/reflection, `README.md`, `submission.json`, clean `docker compose up --build -d` verification, and final Git push. |

## Critical Dependencies
- **Runtime:** Python `3.11.9` (`.venv`), pinned dependencies in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `fastapi`, `uvicorn`, `mlflow`, `dvc`, `pytest`, `httpx`, `prometheus-client`, `python-dotenv`, `requests`, `PyYAML`).
- **Containers:** Docker Engine & Docker Compose v5 (`python:3.11-slim`, `prom/prometheus:v2.55.1`, `grafana/grafana:11.4.0`, `prom/alertmanager:v0.27.0`).
- **External / Secrets (runtime only, never committed):** `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `ROLL_NO`, `SLACK_WEBHOOK_URL`, and GitHub/registry credentials for CI image push.

## Most Important Assessment Requirements
1. **Student Endpoints (port 8000):** `/health`, `/ready`, `/prediction/latest`, `/metrics` (exact required Prometheus metric names), `/agent/status`.
2. **Instructor API Contract:** `GET /v1/session`, `GET /v1/bars?limit=750`, idempotent `POST /v1/predictions`, and v2 `POST /v1/agent-events` (`evidence_id` <= 128 chars, <= 64 KiB, retries until `evidence_deadline_utc`).
3. **Reliability & Persistence:** Persist payload before sending; retry identical envelope on transient errors; never revise an accepted prediction; preserve snapshots, receipts, and JSONL traces across restarts.
4. **Autonomous Adaptation:** Actionable drift/bias automatically triggers retrain -> quality gate -> automatic promotion or rejection/fallback, with both paths verified in tests.
5. **Evidence & Submission:** `PLAN.md`, `DECISIONS.md`, `challenge.md`, `prompts.jsonl`, `submission.json`, `evidence/`, `README.md`, CI workflow, and pushed repository.

## Risks Discovered During Preflight
1. **Dataset Schema Discrepancy:** Provided `all_stocks_5yr.csv` (619,040 rows, 505 tickers, 7 columns including `Name`) differs from `project_statement.md`'s 6-column `nvda.csv` (`date,open,high,low,close,volume`) and `env.example.txt`'s `DATASET_PATH=/data/nvda.csv`. Ingestion must handle both seamlessly without mutating the original file.
2. **Docker Desktop Daemon State:** Docker Desktop was stopped on the host and requires the Desktop app/daemon to be running for container builds and Compose execution.
3. **Host Tooling (`make`):** `make` is not installed natively on Windows PowerShell; provide both a `Makefile` (for Linux/CI/containers) and documented single-command PowerShell equivalents.
4. **Default Python Version (`3.14` vs `3.11`):** `py` defaults to Python `3.14.4`, which risks wheel/compatibility issues with `mlflow`/`dvc`. Always use `.venv` built on Python `3.11.9`.
5. **Repository Naming:** Local remote is currently `MLOPs_project.git`; assessment requires `nvda-<ROLL_NO>` at submission time.

## Plan Evolution & Audit Log
- **Preflight -> Phase 1:** Initialized DVC with repo-local `./dvc_store` and versioned snapshots `v1` (1,233 rows) and `v2` (1,259 rows) with recorded SHA-256 and MD5 hashes in `evidence/data_versions.json`. Added `pyproject.toml` (`pythonpath = ["."]`) so `pytest` resolves `src` reliably.
- **Phase 2:** Switched MLflow backend from deprecated file store to `sqlite:///artifacts/mlflow.db` (MLflow 3.18), fixed incumbent out-of-sample comparison leakage in `train.py`, and exported lineage to `evidence/mlflow_runs.json`.
- **Phases 3–4:** Built FastAPI service, autonomous replay agent, statistical/bias drift detector, non-blocking retrain + quality gate, and v2 `/v1/agent-events` delivery; added explicit promote, reject-fallback, and restart-persistence tests plus `evidence/dev_simulation/`.
- **Phases 5–7 & Audit Fixes:** Fixed CI `build-and-publish` failure by restoring `data/nvda.csv` directly from DVC `dvc_store/` inside `Dockerfile`, installed `make` in the container, made `make train` replay-aware (`state.json["history_bars"]` in `replay` mode), and fixed Alertmanager Slack template newlines. Verified Alertmanager-to-Slack delivery (`alertmanager_notifications_total{integration="slack"}=1`, 0 failures) and 33/33 passing tests on host and inside container.

