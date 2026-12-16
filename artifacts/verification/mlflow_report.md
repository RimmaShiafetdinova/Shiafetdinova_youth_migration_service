# MLflow: эксперимент и реестр

Tracking URI: `sqlite:////Users/shadownight/Documents/Codex/2026-12-16/https-github-com-rimmashiafetdinova-shiafetdinova-youth/work/verify/mlflow.db`, эксперимент `youth-migration`.

## Запуски

| run_id       | model_version   | role                 | model_type   | feature_set       |   test_macro_f1 |   eval_accuracy | gate    | data_version   | git_commit   | airflow_run_id   |
|:-------------|:----------------|:---------------------|:-------------|:------------------|----------------:|----------------:|:--------|:---------------|:-------------|:-----------------|
| f51278cba633 | baseline-v1     | baseline             | logreg       | total_only_v1     |          0.6888 |          0.5455 | blocked | 2ee9dc3ae0a5   | bbbbff5      | manual           |
| dbb890307731 | candidate-v2    | candidate            | logreg       | directions_gap_v2 |          0.858  |          0.8182 | passed  | 2ee9dc3ae0a5   | bbbbff5      | manual           |
| befe70dd0c46 | candidate-v3    | candidate            | gboost       | directions_gap_v2 |          0.8304 |          0.7273 | blocked | 2ee9dc3ae0a5   | bbbbff5      | manual           |
| 67563f37ac59 | degraded-v4     | degradation-scenario | logreg       | directions_gap_v2 |          0.653  |          0.6364 | blocked | 2ee9dc3ae0a5   | bbbbff5      | manual           |
| 6b2d76cc1a1a | candidate-v5    | candidate            | logreg       | directions_v1     |          0.867  |          0.9091 | passed  | 2ee9dc3ae0a5   | bbbbff5      | manual           |

## Model Registry: `youth-migration-classifier`

| Версия реестра | model_version | run_id | Алиас |
| --- | --- | --- | --- |
| 1 | candidate-v2 | dbb890307731 | champion |
| 2 | candidate-v5 | 6b2d76cc1a1a |  |
