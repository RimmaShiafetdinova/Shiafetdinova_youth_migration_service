# Паспорт проекта

Идентификаторы MLflow ниже относятся к демонстрационному прогону автора (`artifacts/mlflow_report.md`).
После запуска в чистом клоне `bash scripts/demo_release_story.sh` у проверяющего появятся новые run ID с теми же метриками и тем же `data_version`.

## 1. Задача

| | |
| --- | --- |
| Задача | По баллам города 0–100 по 12 направлениям Индекса качества жизни ВЭБ.РФ определить миграционный баланс молодежи: отток / баланс / приток |
| Пользователь | Аналитик регионального проектного офиса или министерства молодежной политики |
| Вариант | В — небольшая ML-модель (scikit-learn, CPU) |
| Версия проекта | сервис 1.0.0, выпущенная модель `candidate-v2` |
| Связь с ВКР | прикладная часть ВКР «Моделирование факторов миграционной привлекательности регионов России для молодежи», гипотезы H1 и H3 |

## 2. Версии и происхождение

| Компонент | Версия |
| --- | --- |
| Репозиторий, commit / tag | [Репозиторий](https://github.com/RimmaShiafetdinova/Shiafetdinova_youth_migration_service), [v1.0.1](https://github.com/RimmaShiafetdinova/Shiafetdinova_youth_migration_service/tree/v1.0.1) |
| Окружение | Python 3.13.18; scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, mlflow 3.18.1, fastapi 0.168.1, pydantic 2.13.5 (`requirements.txt`); Airflow 3.1.8 в отдельном окружении |
| Данные | синтетика со структурой Индекса, `ymig.synthetic.generate_cities(n=270, seed=42)`; `data_version = 2ee9dc3ae0a5` (SHA-256 таблицы, `data/processed/manifest.json`); разбиение 189 / 81, стратифицированное, seed 42 |
| Eval | `eval/eval_cases_v1.jsonl`, 16 случаев, SHA-256 `efe11e06b80c…41c21f7` (`eval/VERSION.md`) |
| Модель | `candidate-v2`: `LogisticRegression(C=1.0)` после `StandardScaler`, seed 42 (`configs/models/candidate_lr.yaml`); обучена в проекте, файл `releases/candidate-v2/model.joblib`, SHA-256 `018168e79888…d82af7eb` (`release.json`) |
| Признаки | набор `directions_gap_v2`: 12 направлений + `edu_work_gap = max(0, образование − работа)` (`ymig/features.py`) |

## 3. Качество

| | |
| --- | --- |
| Главная метрика | macro-F1 на отложенной выборке (81 город) |
| Порог выпуска | macro-F1 ≥ 0,75; eval_accuracy ≥ 0,70; все невалидные случаи отклонены; регрессия к текущему выпуску ≤ 0,02 (`configs/gate.yaml`) |
| Baseline `baseline-v1` | macro-F1 0,689, eval 0,545 — заблокирован |
| Кандидат `candidate-v2` | macro-F1 0,858, eval 0,818 — выпущен |
| Ошибка 1 | «Баланс» принят за «отток» — 6 из 10 ошибок теста; «Город 236»: жилье 36,9 при работе 56,3, сальдо −0,59, прогноз «отток» с вероятностью 0,58 |
| Ошибка 2 | Случай b05 «Красивая среда, слабая экономика»: досуг и благоустройство 85, жилье 40, работа 45; ожидается «баланс», прогноз «приток» (0,46 против 0,40) — экстраполяция за пределы обучающих значений |

## 4. MLflow

| | |
| --- | --- |
| Experiment | `youth-migration` (tracking `sqlite:///mlflow.db`) |
| Runs | baseline `e2431c0ceb5a…`, candidate-v2 `8f335d80a4574d979f2f597cbf88e4dc`, повтор v2 `94f11f81eb87…`, v3 `c4ae8a837c09…`, v4 `b54ba4b10f46…`, v5 `824099d89267…` |
| Выпуск | run `8f335d80a4574d979f2f597cbf88e4dc` (Airflow run `manual__2026-12-15T10:48:38.552467+00:00`) |
| Registry | `youth-migration-classifier` v1 = candidate-v2, алиас `champion`; v2 = candidate-v5 (снята откатом) |
| Артефакты run | `config/`, `evaluation/{metrics.json, errors.csv, eval_predictions.csv, confusion_matrix.png, meta.json, gate_result.json}`, `model/` |
| Лог запроса | `artifacts/monitoring/requests_sample.jsonl`: `request_id`, `model_version`, статус, время, класс |

## 5. Pipeline и Airflow

| | |
| --- | --- |
| Шаги | `prepare → train → evaluate → validate → publish` (`pipeline/`), одной командой — `python -m pipeline.run_all --model-config configs/models/candidate_lr.yaml` |
| DAG | `youth_migration_pipeline` (`dags/youth_migration_pipeline.py`), ручной запуск, параметр `model_config` |
| Успешный запуск | `manual__2026-12-15T10:48:38.552467+00:00`, candidate-v2: все 5 задач `success` |
| Заблокированный запуск | `manual__2026-12-15T10:48:03.896503+00:00`, baseline: `validate=failed`, `publish=upstream_failed` |
| Повтор | `manual__2026-12-15T10:49:17.509656+00:00`: тот же хеш модели, `publish` — «уже выпущена, копию не трогаю», история выпусков не изменилась |
| Подтверждения | `artifacts/airflow/{dag_runs.txt, task_states.txt, run1_baseline.log, run2_candidate_v2.log, run3_repeat_v2.log}` |

## 6. Сервис, контейнер, CI

| | |
| --- | --- |
| API | `POST /predict`, `GET /health`, `GET /version` (`app/main.py`) |
| Docker | `Dockerfile`, тег `youth-migration:candidate-v2`, commit в label `org.opencontainers.image.revision` |
| Тесты | 22 теста (`tests/`): health и version, успешный прогноз, ошибки ввода (диапазон, NaN, текст, пропуск, лишнее поле, пустое тело, размер), журнал без содержимого, 503 без модели, правила gate, целостность eval |
| CI | [Конфигурация](.github/workflows/ci.yml) в `.github/workflows/ci.yml`: pytest → baseline должен быть заблокирован → candidate-v2 выпускается → сборка образа → smoke-test контейнера |
| Smoke-test | `scripts/smoke_test.py`: health, version (с проверкой ожидаемой версии), валидный прогноз, отказ 422 |

## 7. Эксплуатация

| | |
| --- | --- |
| Метрики | доля 5xx ≤ 5 %, p95 ≤ 200 мс, сдвиг доли класса ≤ 0,25 (`configs/monitoring.yaml`); на демо p50 около 4,5 мс, p95 около 6,3 мс, 5xx нет |
| Качество после выпуска | `pipeline.post_release_check` на поздно пришедших метках: откат, если macro-F1 < 0,75, падение > 0,05 или предыдущая версия лучше > 0,02 |
| Сценарий ухудшения | v5 выпущена (0,867), на «следующем году» с большей долей городов-вузов — 0,817 против 0,864 у v2 → рекомендован откат (`artifacts/monitoring/post_release_candidate-v5.json`) |
| Rollback | `python -m pipeline.rollback --to candidate-v2` → перезапуск сервиса или `docker run -e MODEL_VERSION=candidate-v2` → `scripts/smoke_test.py --expect-version candidate-v2` → `post_release_check` = KEEP |
| Ресурсы | CPU, без GPU и сети; инференс около 5 мс; вход около 200 байт, лимит 4 КБ; RAM сервиса около 200 МБ; модель около 2,5 КБ; денежная стоимость 0 |
| Безопасность | строгая схема и лимит тела; ошибки без присланных значений и traceback; в журнале нет содержимого запроса; секретов нет, `.env` в `.gitignore`; загрузка моделей только из `releases/` |

## 8. Ограничения

Данные синтетические. Связь, а не причинность. Объяснение «слабых направлений» эвристическое.

## 9. Повторная проверка от 16 декабря 2026 года

В исходном отчёте Airflow и MLflow запуск выполнялся вне Git, поэтому в MLflow указан `unknown`. Для проверки воспроизводимости на коммите `bbbbff5` выполнены пять запусков через Bash на Python 3.13.14. [Отчёт MLflow](artifacts/verification/mlflow_report.md) подтверждает те же метрики и решения gate. [Повторный выпуск](artifacts/verification/release.json) имеет собственный хеш файла и run ID `dbb8903077314b4c85a62f6dea6370ca`. После [отката](artifacts/verification/rollback.txt) текущей снова стала candidate-v2.

Прошли 22 теста pytest. В Dockerfile коммита `bef41a9` исправлены права на файлы выпуска. Образ `youth-migration:check-bef41a9` прошёл [пять проверок API](artifacts/verification/docker-smoke.txt) локально.
