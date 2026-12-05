.PHONY: test train up down ps logs

test:
	pytest -v

train:
	python -m src.ml.train --dataset $${DATASET_PATH:-data/nvda.csv} --model-dir $${MODEL_DIR:-artifacts/models} --evidence-dir $${EVIDENCE_PATH:-evidence} --tracking-uri $${MLFLOW_TRACKING_URI:-sqlite:///artifacts/mlflow.db}

up:
	docker compose up --build -d

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs --tail=100
