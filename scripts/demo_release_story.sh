#!/usr/bin/env bash
# Полная история выпусков без Airflow, с чистого листа:
#   baseline-v1 (блок) -> candidate-v2 (выпуск) -> candidate-v3 (блок по регрессии)
#   -> degraded-v4 (блок) -> candidate-v5 (выпуск) -> пострелизная проверка (откат)
#   -> rollback на candidate-v2 -> повторная проверка (keep).
# Запуск из корня репозитория:  bash scripts/demo_release_story.sh
set -u
PY=${PYTHON:-python}
export MLFLOW_DISABLE_TELEMETRY=true

step() { echo; echo "=== $*"; }

step "0. Проверка чистого окружения"
cd "$(dirname "$0")/.." || exit 1
for path in mlflow.db mlruns artifacts/models releases data/processed; do
    if [[ -e "$path" ]]; then
        echo "Найдены результаты предыдущих запусков ($path). Запустите демо в чистой копии проекта." >&2
        exit 1
    fi
done

step "1. baseline-v1: ожидаем блокировку gate"
$PY -m pipeline.run_all --model-config configs/models/baseline.yaml && { echo "ОШИБКА: baseline не должен пройти"; exit 1; }

step "2. candidate-v2: ожидаем выпуск"
$PY -m pipeline.run_all --model-config configs/models/candidate_lr.yaml || exit 1

step "3. candidate-v3 (бустинг): ожидаем блокировку по регрессии"
$PY -m pipeline.run_all --model-config configs/models/candidate_gb.yaml && { echo "ОШИБКА: v3 не должна пройти"; exit 1; }

step "4. degraded-v4 (испорченные метки): ожидаем блокировку"
$PY -m pipeline.run_all --model-config configs/models/degraded.yaml && { echo "ОШИБКА: v4 не должна пройти"; exit 1; }

step "5. candidate-v5 (без признака разрыва): ожидаем выпуск"
$PY -m pipeline.run_all --model-config configs/models/candidate_simple.yaml || exit 1

step "6. Пострелизная проверка v5 на поздних метках: ожидаем рекомендацию отката"
$PY -m pipeline.post_release_check && { echo "ОШИБКА: ожидалась рекомендация отката"; exit 1; }

step "7. Откат на candidate-v2"
$PY -m pipeline.rollback --to candidate-v2 || exit 1

step "8. Повторная проверка после отката: ожидаем keep"
$PY -m pipeline.post_release_check || exit 1

step "Готово. Текущий выпуск:"
cat releases/current.json
