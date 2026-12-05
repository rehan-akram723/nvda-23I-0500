# Individualized Engineering Exercise (`23I-0500`)

## Scope Confirmation
The instructor confirmed during the lab session that the 4-hour NVDA Market Intelligence engineering assessment itself serves as the individualized engineering exercise (no separate mid-lab sub-prompt issued). Below are the concrete engineering diagnoses, root-cause fixes, and executed verifications performed directly against our system.

---

## Engineering Diagnoses & Root-Cause Resolutions

### 1. Multi-Ticker Source Schema vs 6-Column Contract
- **Symptom / Discrepancy:** The provided CSV (`all_stocks_5yr.csv`, 29.58 MB, 619,040 rows, 505 tickers) includes a `Name` column, whereas `project_statement.md` specifies a 6-column NVDA-only schema (`date,open,high,low,close,volume`) and `env.example.txt` sets `DATASET_PATH=/data/nvda.csv`.
- **Root Cause & Fix:** Kept `all_stocks_5yr.csv` unmodified and implemented dual-schema ingestion in `src/data/ingestion.py` (accepting 6-column NVDA CSVs or filtering `Name == "NVDA"` case-insensitively on 7-column CSVs). Validated 1,259 chronological NVDA rows (`2013-02-08` to `2018-02-07`, 0 nulls, 0 OHLCV violations) and versioned DVC snapshots `v1` (1,233 rows) and `v2` (1,259 rows) in `./dvc_store` (`evidence/data_versions.json`).

### 2. GitHub Actions CI Run `#1` Build Failure on DVC-Tracked Data
- **Symptom:** CI job `test` passed, while `build-and-publish` failed during Docker image build.
- **Root Cause & Fix:** `data/nvda.csv` is DVC-tracked and gitignored, so a fresh CI checkout does not contain `data/nvda.csv` in the Docker build context unless restored. Created `src/data/restore_dvc.py` (verifying exact MD5 `42b763422347afac23e5491c4f9b03a7` from `data/nvda.csv.dvc` against `dvc_store/`), updated `Dockerfile` and `compose.yaml` to restore `data/nvda.csv` and `/data/nvda.csv` inside the image build, and verified CI Run `#2` (`09952e2`) passed and published to GHCR.

### 3. Container Test Isolation, MLflow 3.18 Backend & In-Sample Leakage Guard
- **Symptom:** Running `pytest` inside the container initially failed 4 tests (`test_student_api_endpoints_ready_unready_and_metrics`, `test_replay_agent_idempotence_retries_malformed_and_evidence`, `test_dvc_tracked_nvda_dataset_is_valid`, `test_active_committed_model_reloads_and_predicts_valid_probability`); MLflow 3.18 also rejected the deprecated file-store tracking backend.
- **Root Cause & Fix:**
  1. `_bootstrap_seed_artifacts` ran unconditionally during `create_app()` lifespan, populating `tmp_path` test directories with `/app/seed_models/`. Scoped bootstrapping to `settings is None` (production container startup only) and copied `./data/nvda.csv` + `./artifacts/models/` into `/app` in `Dockerfile`.
  2. Migrated MLflow tracking URI to `sqlite:///artifacts/mlflow.db` and exported lineage runs (`nvda-v1-logreg` promoted, `nvda-v2-rf` rejected) to `evidence/mlflow_runs.json`.
  3. Guarded incumbent comparison in `src/ml/train.py` so an incumbent trained past `val_start_date` uses its stored out-of-sample validation metrics instead of in-sample re-evaluation.

### 4. Hash Parity & Adversarial Live-Replay Hardening
- **Symptom:** Programmatic audit caught a truncated `data_sha256` in `evidence/data_versions.json` v2 and three potential live-replay edge cases in `src/agent/agent.py`.
- **Root Cause & Fix:**
  1. Corrected `evidence/data_versions.json` v2 `data_sha256` to `6037638e0fd9636d2809a520d7210c8c74c55f47d76f0d87f249b85ff44acbd8` (verified equal to `evidence/model_manifest.json` and `compute_canonical_data_sha256`).
  2. Hardened `src/agent/agent.py` to: (a) log `VALIDATE (HISTORICAL_INVALID_SKIPPED)` and continue predicting clean `as_of` bars if an earlier bar was left un-repaired by upstream; (b) automatically realign `trained_through <= as_of` via `_ensure_causal_model_cutoff` if replay operates on an earlier date slice; and (c) enforce `session_id` parity plus rising-edge/cooldown gating on drift retrains.

---

## Executed Verification & Supporting Evidence

| Area | Verification Command / Check | Observed Result & Evidence |
|---|---|---|
| **Test Suite (Host & Container)** | `pytest -v` and `docker compose exec -T app make test` | **35 passed** on host Python `3.11.9` and inside rebuilt `nvda-app` container. |
| **Data & Model Lineage** | `dvc status`, `src.ml.export_mlflow`, hash parity check | `Data and pipelines are up to date`; v2 `data_sha256` matches `model_manifest.json`; 2 MLflow runs exported in `evidence/mlflow_runs.json`. |
| **Compose & Student API** | `docker compose up --build -d`, `curl localhost:8000/{health,ready,agent/status,metrics}` | All 4 containers up (`nvda-app` healthy); `/health` `200`, `/ready` `200` (`nvda-v1-logreg`), all required `nvda_*` metrics exposed. |
| **Monitoring & Slack Alert** | Prometheus `/api/v1/targets`, Grafana `/api/search`, Alertmanager `POST /api/v2/alerts` | Prometheus scrape `"up"` (`nvda_model_ready=1`); Grafana `"NVDA Market Intelligence - MLOps Overview"` live; `alertmanager_notifications_total{integration="slack"}=1` (`failed=0`, `evidence/slack_alert_evidence.json`). |
| **Autonomous Replay Simulation** | `python -m src.agent.simulate_replay` | Full trace (`PROMOTE`, `REJECT`, `INVALID_DATA`, `503` retry, central `POST /v1/agent-events` receipts) saved in `evidence/dev_simulation/`. |
| **Kubernetes Bonus (+5)** | `kubectl apply -f k8s/`, `kubectl scale deployment/nvda-app --replicas=3`, `curl localhost:30080/{health,ready}` | `3/3` pods `Running` with `/health` and `/ready` probes passing on `NodePort 30080` (`evidence/k8s_evidence.txt`). |
| **Secret Hygiene** | `git grep` for webhook/secrets & `git check-ignore -v .env` | `.env` gitignored; zero secrets committed to Git. |
