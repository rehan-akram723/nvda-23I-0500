# NVDA Market Intelligence (Roll No: 23I-0500)

Self-operating ML prediction, drift-monitoring, and operational evidence service for next-session NVDA direction (`UP` / `DOWN`) and calibrated probability (`probability_up` in `[0, 1]`).

## Architecture Overview
- **Data & Versioning (`src/data/`, DVC):** Supports both canonical 6-column NVDA CSVs and 7-column multi-ticker CSVs (`Name == "NVDA"`), enforces strict OHLCV/date validation, computes canonical `data_sha256`, and tracks snapshots `v1` and `v2` in DVC (`localstore` remote `./dvc_store`).
- **Leakage-Safe ML & Lineage (`src/ml/`, MLflow):** Computes 15 strictly causal backward-looking features (`MIN_LOOKBACK = 20`) from observations `<= t`, excludes the unlabeled final row, logs chronological 80/20 evaluation against the 60-session causal baseline to MLflow (`sqlite:///artifacts/mlflow.db`), and enforces a frozen Brier-based quality gate with SHA-256 verification and rollback.
- **FastAPI & Autonomous Replay Agent (`src/api/`, `src/agent/`):** Serves `/health`, `/ready`, `/prediction/latest`, `/metrics`, and `/agent/status` on port `8000`. In `DATA_MODE=replay`, a background listener polls `GET /v1/session` and `GET /v1/bars`, discards mismatched snapshots, archives raw snapshots once, persists idempotent prediction envelopes before `POST /v1/predictions`, retries transient `503`/`429`/network failures identically, and flushes v2 `POST /v1/agent-events` operational evidence until `evidence_deadline_utc`.
- **Monitoring & Adaptation (`src/monitoring/`, `monitoring/`):** Exposes required `nvda_*` Prometheus metrics, evaluates statistical KS/volatility/volume drift and matured calibration bias on validated bars, triggers non-blocking retraining (`>= 120` rows; queues blocked retrains until sufficient data arrives), and promotes or rejects candidates automatically. Prometheus, Grafana, and Alertmanager (Slack routing) run alongside the API in Docker Compose.

## Quick Start (Docker Compose)
1. Create your private `.env` from `.env.example` (never commit `.env`):
   ```bash
   cp .env.example .env
   # Set SLACK_WEBHOOK_URL (and MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID for replay)
   ```
2. Build and start the entire stack (`app`, `prometheus`, `alertmanager`, `grafana`):
   ```bash
   docker compose up --build -d
   ```
3. Inspect status, logs, or stop without deleting named volumes:
   ```bash
   docker compose ps
   docker compose logs --tail=100
   docker compose down
   ```

## Configuration-Only Mode Switch (`offline` vs `replay`)
- **Offline mode (`DATA_MODE=offline`):** Starts without central credentials, makes zero external API calls, and serves `/health`, `/ready`, `/metrics`, `/agent/status` using `DATASET_PATH`.
- **Replay mode (`DATA_MODE=replay`):** Requires `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN`, and `SESSION_ID`. Automatically starts the authenticated background polling listener at container boot.

## Single-Command Test & Train
- **Inside Linux/macOS/CI or running container:**
  ```bash
  make test
  make train
  # Or via Compose:
  docker compose exec -T app pytest -v
  docker compose exec -T app python -m src.ml.train --dataset /data/nvda.csv --model-dir /artifacts/models --evidence-dir /evidence
  ```
- **Windows PowerShell (local `.venv`):**
  ```powershell
  .\.venv\Scripts\pytest.exe -v
  .\.venv\Scripts\python.exe -m src.ml.train --dataset data/nvda.csv --model-dir artifacts/models --evidence-dir evidence --tracking-uri sqlite:///artifacts/mlflow.db
  ```

## Local Service URLs & Endpoints
- **Student API:** `http://localhost:8000` (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`)
- **Prometheus:** `http://localhost:9090`
- **Alertmanager:** `http://localhost:9093`
- **Grafana:** `http://localhost:3000` (default `admin` / `admin` unless `GRAFANA_ADMIN_PASSWORD` is set)

## Kubernetes Deployment & Scaling (Bonus)
Manifests in `k8s/` (`configmap.yaml`, `deployment.yaml`, `service.yaml`, `hpa.yaml`) configure `/health` liveness and `/ready` readiness probes, `NodePort` `30080`, and CPU-based `HorizontalPodAutoscaler` (`1–4` replicas):
```bash
kubectl apply -f k8s/
kubectl rollout status deployment/nvda-app
kubectl scale deployment/nvda-app --replicas=3
kubectl get pods,svc,hpa
curl -fsS http://localhost:30080/health && curl -fsS http://localhost:30080/ready
```

## Commercial Limitations
- This is a simulated equity research intelligence service, not investment advice or trade execution; no real money or returns are guaranteed.
- Next-day equity direction exhibits high irreducible noise (near coin-flip entropy), and sudden market regime shifts or delayed/malformed upstream bars can degrade calibration or require abstention (`INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`).
- During `DATA_MODE=replay`, no external market APIs or future labels are accessed; reliability depends on upstream session/bar availability before deadlines.
