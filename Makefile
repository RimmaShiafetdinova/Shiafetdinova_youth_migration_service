# Короткие команды. Все они — обертки над командами из README.
PY ?= python
CONFIG ?= configs/models/candidate_lr.yaml
PORT ?= 8000
IMAGE ?= youth-migration
TAG ?= candidate-v2

.PHONY: setup test pipeline demo eval serve smoke monitor rollback mlflow-ui airflow-test docker-build docker-run

setup:            ## окружение проекта
	$(PY) -m venv .venv && .venv/bin/pip install -r requirements.txt

test:             ## тесты API, quality gate, данных
	$(PY) -m pytest -q

pipeline:         ## prepare -> train -> evaluate -> validate -> publish для CONFIG
	$(PY) -m pipeline.run_all --model-config $(CONFIG)

demo:             ## вся история выпусков и отката с чистого листа
	PYTHON=$(PY) bash scripts/demo_release_story.sh

serve:            ## сервис на текущем выпуске
	$(PY) -m uvicorn app.main:app --port $(PORT)

smoke:            ## smoke-test запущенного сервиса
	$(PY) scripts/smoke_test.py --url http://127.0.0.1:$(PORT)

monitor:          ## сводка журнала запросов и пострелизная проверка
	$(PY) scripts/log_summary.py; $(PY) -m pipeline.post_release_check

rollback:         ## откат на предыдущий выпуск
	$(PY) -m pipeline.rollback

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

airflow-test:     ## один запуск DAG без планировщика (нужно окружение Airflow, см. README)
	airflow dags test youth_migration_pipeline --conf '{"model_config": "$(CONFIG)"}'

docker-build:
	docker build --build-arg GIT_COMMIT=$$(git rev-parse --short HEAD) -t $(IMAGE):$(TAG) .

docker-run:
	docker run --rm -p $(PORT):8000 $(IMAGE):$(TAG)
