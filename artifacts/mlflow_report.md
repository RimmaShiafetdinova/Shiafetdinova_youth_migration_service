# MLflow: эксперимент и реестр

Tracking URI: `sqlite:///mlflow.db`, эксперимент `youth-migration`.

## Запуски

| run_id       | model_version   | role                 | model_type   | feature_set       |   test_macro_f1 |   eval_accuracy | gate    | data_version   | git_commit   | airflow_run_id                           |
|:-------------|:----------------|:---------------------|:-------------|:------------------|----------------:|----------------:|:--------|:---------------|:-------------|:-----------------------------------------|
| e2431c0ceb5a | baseline-v1     | baseline             | logreg       | total_only_v1     |          0.6888 |          0.5455 | blocked | 2ee9dc3ae0a5   | unknown      | manual__2026-12-15T10:48:03.896503+00:00 |
| 8f335d80a457 | candidate-v2    | candidate            | logreg       | directions_gap_v2 |          0.858  |          0.8182 | passed  | 2ee9dc3ae0a5   | unknown      | manual__2026-12-15T10:48:38.552467+00:00 |
| 94f11f81eb87 | candidate-v2    | candidate            | logreg       | directions_gap_v2 |          0.858  |          0.8182 | passed  | 2ee9dc3ae0a5   | unknown      | manual__2026-12-15T10:49:17.509656+00:00 |
| c4ae8a837c09 | candidate-v3    | candidate            | gboost       | directions_gap_v2 |          0.8304 |          0.7273 | blocked | 2ee9dc3ae0a5   | unknown      | manual                                   |
| b54ba4b10f46 | degraded-v4     | degradation-scenario | logreg       | directions_gap_v2 |          0.653  |          0.6364 | blocked | 2ee9dc3ae0a5   | unknown      | manual                                   |
| 824099d89267 | candidate-v5    | candidate            | logreg       | directions_v1     |          0.867  |          0.9091 | passed  | 2ee9dc3ae0a5   | unknown      | manual                                   |

## Model Registry: `youth-migration-classifier`

| Версия реестра | model_version | run_id | Алиас |
| --- | --- | --- | --- |
| 1 | candidate-v2 | 8f335d80a457 | champion |
| 2 | candidate-v5 | 824099d89267 |  |
