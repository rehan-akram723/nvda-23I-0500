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
