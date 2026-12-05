.PHONY: test train up down ps logs k8s-up k8s-scale k8s-down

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

k8s-up:
	kubectl apply -f k8s/

k8s-scale:
	kubectl scale deployment/nvda-app --replicas=3

k8s-down:
	kubectl delete -f k8s/
