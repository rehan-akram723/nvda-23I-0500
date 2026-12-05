# Architecture & Environment Decisions

This document records key environment, dependency, and design decisions made during preflight and implementation.

## 1. Python Runtime Selection (Preflight)
- **Decision:** Use **Python 3.11.9** inside a project-local `.venv` (`py -3.11 -m venv .venv`) and `python:3.11-slim` for container builds.
- **Rationale:** The Windows host has both Python `3.14.4` (default `py` launcher) and Python `3.11.9`. Python `3.11.9` has mature, prebuilt binary wheels across `mlflow==3.18.0`, `dvc==3.67.1`, `pandas==3.1.2`, `numpy==2.4.6`, and `scikit-learn==1.9.1`, avoiding compilation failures and runtime incompatibilities (`pip check` passes with zero broken requirements).
- **Risk:** Running bare `py` on Windows invokes Python `3.14.4` instead of `.venv`. All local commands must invoke `.\.venv\Scripts\python.exe` or activate `.venv`.

## 2. Dataset Schema & Unmodified Source Handling (Preflight)
- **Decision:** Keep the instructor-provided `all_stocks_5yr.csv` completely unmodified, and design the data ingestion layer to accept **both**:
  1. The 6-column NVDA-only schema documented in `project_statement.md` (`date,open,high,low,close,volume`), and
  2. The 7-column multi-ticker CSV provided in the repository (`all_stocks_5yr.csv`, which adds `Name`), automatically filtering to `Name == "NVDA"` and normalizing to the canonical 6 columns.
- **Rationale:** `all_stocks_5yr.csv` contains 619,040 rows across 505 tickers (including 1,259 clean, chronological NVDA rows from `2013-02-08` to `2018-02-07` with 0 nulls and 0 OHLCV violations), whereas `env.example.txt` sets `DATASET_PATH=/data/nvda.csv`. Supporting both formats guarantees seamless operation in both local development and grading/replay containers.

## 3. Pinned Docker Base & Monitoring Images (Preflight)
- **Decision:** Pin explicit stable tags rather than `latest`:
  - `python:3.11-slim`
  - `prom/prometheus:v2.55.1`
  - `grafana/grafana:11.4.0`
  - `prom/alertmanager:v0.27.0`
- **Rationale:** Prevents unexpected breaking changes across rebuilds, CI runs, and instructor evaluation.

## 4. `make` Availability on Windows Host (Preflight)
- **Decision:** Provide a standard `Makefile` (`make test`, `make train`, etc.) for Linux/CI/container environments, and document exact single-command PowerShell equivalents in `README.md`.
- **Rationale:** `make` is not installed natively on the Windows host, while CI (GitHub Actions Ubuntu) and Linux containers expect `make`.

## 5. Repository Naming & Git Hygiene (Preflight)
- **Decision:** Exclude `.venv/`, `.env` (and `.env.*` except `.env.example` / `env.example.txt`), Python/pytest caches, `mlruns/`, `.dvc/tmp/`, `.dvc/cache/`, and secrets via `.gitignore`.
- **Note:** The current Git remote is `MLOPs_project.git`; before final submission, ensure the repository is hosted/renamed as `nvda-<ROLL_NO>` with instructor read access as required by `project_statement.md`.

## 6. ML Design, Feature Causality & Quality Gate (Phase 2)
- **Features (`MIN_LOOKBACK = 20`):** 15 strictly causal backward-looking indicators (`ret_{1,3,5,10,20}d`, `intraday_ret`, `hl_range`, `close_pos`, `vol_{5,20}d`, `ma_ratio_5_20`, `price_to_sma20`, `log_vol_ratio_20`, `up_frac_{20,60}`) computed exclusively from observations `<= t`. Final unlabeled bar is excluded from supervised training, and `trained_through` reflects `bars[max_t + 1]["date"]`.
- **Model Selection & Tracking:** Evaluated regularized `LogisticRegression` (`C=0.1`, `StandardScaler`) and shallow `RandomForestClassifier` (`max_depth=4`, `min_samples_leaf=20`) on a strict chronological 80/20 split using Brier score, raw accuracy, balanced accuracy, and skill vs the 60-session causal baseline, logged to MLflow (`sqlite:///artifacts/mlflow.db`).
- **Frozen Quality Gate:** A candidate promotes only if `val_brier <= 0.265`, `val_brier <= baseline_brier + 0.015`, and (when an incumbent exists) `val_brier <= incumbent_val_brier` (comparing out-of-sample metrics to prevent in-sample leakage). On `data/nvda.csv`, `nvda-v1-logreg` (`val_brier=0.24569` < `baseline=0.24989`, `acc=56.05%`) promoted while `nvda-v2-rf` (`val_brier=0.24953`) was rejected and did not replace the active model.

## 7. Drift/Bias Policy, Autonomous Agent & Evidence Architecture (Phases 3–4)
- **Statistical Drift & Bias Policy (Frozen):** Evaluated strictly on validated clean bars (`DRIFT_RECENT_WINDOW = 20` vs up to `250` reference bars, minimum `40` reference bars) using two-sample KS tests (`stat >= 0.35` and `p < 0.01`) on `ret_1d`, `hl_range`, and `log1p(volume)`, plus volatility ratio (`<= 0.4` or `>= 2.0`) and volume ratio (`<= 0.4` or `>= 2.2`). When `>= 10` matured prediction outcomes exist, systematic calibration bias (`|mean(prob) - mean(actual)| >= 0.20`) or realized Brier (`>= 0.30`) also triggers drift. Malformed records are rejected as `INVALID_DATA` and never treated as statistical drift.
- **Autonomous Agent & Idempotence:** Every `OPEN` event verifies `(session_id, event_id, as_of)` parity, archives the initial raw snapshot once, persists the exact prediction/abstention payload to `state.json` before POSTing, and retries transient `503`/`429`/network errors with the identical payload while never creating duplicate predictions for accepted events.
- **Non-Blocking Retrain & Central Evidence:** Actionable drift triggers asynchronous background retraining (`>= 120` labeled rows required; otherwise records `BLOCKED_INSUFFICIENT_DATA` and auto-resumes once sufficient bars accumulate) so on-time predictions are never delayed. Central v2 evidence (`POST /v1/agent-events`) is queued persistently and flushed after prediction submission through `FINISHED` / `evidence_deadline_utc`.

## 8. Containerization, Persistence & Alertmanager Secret Injection (Phase 5)
- **Single-Command Compose & Named Volumes:** `compose.yaml` orchestrates `app` (FastAPI + background replay agent), `prometheus`, `alertmanager`, and `grafana` over bridge network `nvda-net` with persistent named volumes (`nvda_evidence`, `nvda_artifacts`, `prometheus_data`, `alertmanager_data`, `grafana_data`). Fresh volumes automatically bootstrap the initial committed model/manifest from `/app/seed_models/` without overwriting retrained models on restarts.
- **Secret-Free Alertmanager Config:** `monitoring/alertmanager/alertmanager.yml.tmpl` keeps `SLACK_WEBHOOK_URL` out of Git; the Alertmanager container entrypoint renders `/tmp/alertmanager.yml` from environment variables at boot (falling back to a disabled local placeholder when unset in offline CI).

## 9. Kubernetes Bonus Deployment & Scaling Policy
- **Probes & Service:** `k8s/deployment.yaml` defines HTTP `livenessProbe` (`GET /health`) and `readinessProbe` (`GET /ready`) against port `8000`, backed by `k8s/service.yaml` (`NodePort 30080`) and `k8s/hpa.yaml` (`autoscaling/v2`, `1–4` replicas on 70% CPU).
- **Scaling Boundary:** Horizontal scaling (`replicas > 1` / HPA) is intended for stateless/offline serving and health checks; in `DATA_MODE=replay`, a single active poller replica (or shared lock) avoids redundant polling against the instructor API.

## 10. Explicit Design Justifications Summary
| Dimension | Chosen Design & Justification |
|---|---|
| **Model family** | Regularized `LogisticRegression` (`C=0.1` + `StandardScaler`) primary, shallow `RandomForestClassifier` (`max_depth=4`, `min_samples_leaf=20`) challenger — CPU-friendly, low-variance on noisy 1,259-row daily bars, calibrated probabilities in `[0, 1]`. |
| **Features** | 15 strictly causal backward-looking features (`MIN_LOOKBACK = 20`) using only `<= t` data; zero future shifts or global scaling. |
| **Architecture & service boundaries** | FastAPI service (`src/api/app.py`, port 8000) separated from autonomous `AgentService` (`src/agent/`), ML lifecycle (`src/ml/`), validation (`src/data/`), and monitoring (`src/monitoring/`); Compose isolates `app`, `prometheus`, `alertmanager`, `grafana`. |
| **Data validation rules** | Strict ISO `YYYY-MM-DD`, positive finite OHLC (`low <= open,close <= high`), nonnegative integer `volume` (zero allowed, fractional rejected), duplicate-date and chronological checks; invalid snapshots trigger `INVALID_DATA` abstention without altering statistical drift. |
| **Experiment design** | Chronological 80/20 split (no shuffling) evaluated by Brier score, raw accuracy, balanced accuracy, and skill vs the 60-session causal baseline, tracked in MLflow (`sqlite:///artifacts/mlflow.db`). |
| **Drift statistic** | 2-sample KS test (`stat >= 0.35`, `p < 0.01`) on `ret_1d`, `hl_range`, `log1p(volume)`, plus volatility ratio `(0.4, 2.0)` and volume ratio `(0.4, 2.2)` on clean bars (`20` recent vs `40–250` reference), and matured bias (`|mean(p)-mean(y)| >= 0.20`) / Brier (`>= 0.30`) after `>= 10` settled outcomes. |
| **Retraining policy** | Actionable drift automatically triggers background retraining if `>= 120` labeled rows exist; otherwise records `BLOCKED_INSUFFICIENT_DATA` and auto-resumes once sufficient clean rows arrive. |
| **Promotion criteria** | Frozen gate: `val_brier <= 0.265`, `val_brier <= baseline_brier + 0.015`, and `val_brier <= incumbent_val_brier` (out-of-sample); passing candidate auto-promotes and hot-reloads; failing candidate is rejected with incumbent preserved and `rollback()` intact. |
| **Failure handling** | Persist exact payload before POST; retry `503`/`429`/transport with identical payload; stop on `401`/`403`/`409`/`422`; discard mismatched `session_id`/`event_id`/`as_of`; abstain explicitly on unsafe/missing data or missing model. |
| **Offline vs replay** | Config-only `DATA_MODE` switch: `offline` reads local CSV and never calls central API; `replay` validates required credentials at boot and auto-starts authenticated polling + v2 `/v1/agent-events` delivery. |



