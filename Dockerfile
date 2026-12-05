FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/nvda.csv /data/nvda.csv
COPY data/nvda.csv ./data/nvda.csv
COPY artifacts/models/ ./artifacts/models/
COPY artifacts/models/ /app/seed_models/
COPY evidence/model_manifest.json /app/seed_evidence/model_manifest.json

ENV PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
