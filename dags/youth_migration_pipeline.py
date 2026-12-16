"""Airflow DAG: prepare -> train -> evaluate -> validate -> publish.

Каждая задача вызывает шаг pipeline как отдельную команду, поэтому DAG не
содержит логики модели и тот же шаг можно запустить без Airflow.
Модель между задачами не передается через XCom: шаги обмениваются путями
в artifacts/ и releases/, а связь с запуском Airflow пишется в MLflow-тег airflow_run_id.

Переменные окружения:
    PROJECT_ROOT     — корень репозитория (по умолчанию — папка выше dags/)
    PIPELINE_PYTHON  — python окружения проекта (Airflow может жить в другом venv)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.sdk import DAG, Param
except ImportError:  # Airflow 2.x
    from airflow import DAG
    from airflow.models.param import Param
    from airflow.operators.bash import BashOperator

PROJECT_ROOT = os.getenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
PYTHON = os.getenv("PIPELINE_PYTHON", "python3")
CONFIG = "{{ params.model_config }}"

ENV = {
    "PROJECT_ROOT": PROJECT_ROOT,
    "AIRFLOW_RUN_ID": "{{ run_id }}",
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
}
if os.getenv("MLFLOW_TRACKING_URI"):
    ENV["MLFLOW_TRACKING_URI"] = os.environ["MLFLOW_TRACKING_URI"]


def step(task_id: str, command: str, **kwargs) -> BashOperator:
    return BashOperator(
        task_id=task_id,
        bash_command=f"cd {PROJECT_ROOT} && {PYTHON} -m {command}",
        env=ENV,
        append_env=False,
        **kwargs,
    )


with DAG(
    dag_id="youth_migration_pipeline",
    description="Выпуск модели миграционной привлекательности городов для молодежи",
    start_date=datetime(2026, 12, 1),
    schedule=None,  # ручной запуск; для регулярных данных — например, "@monthly"
    catchup=False,
    max_active_runs=1,  # два запуска не пишут в artifacts/ одновременно
    params={
        "model_config": Param("configs/models/candidate_lr.yaml", type="string",
                              description="Конфиг модели из configs/models/"),
    },
    default_args={"retries": 0},
    tags=["ml-lifecycle", "youth-migration"],
) as dag:
    prepare = step(
        "prepare", "pipeline.prepare --data-config configs/data.yaml",
        retries=2, retry_delay=timedelta(seconds=10),  # временный сбой чтения источника — повторяем
    )
    train = step("train", f"pipeline.train --model-config {CONFIG}", retries=1, retry_delay=timedelta(seconds=10))
    evaluate = step("evaluate", f"pipeline.evaluate --model-config {CONFIG}")
    # Провал gate — не временный сбой: повтор не поможет, поэтому retries=0
    validate = step("validate", f"pipeline.validate --model-config {CONFIG}", retries=0)
    publish = step("publish", f"pipeline.publish --model-config {CONFIG}")

    prepare >> train >> evaluate >> validate >> publish
