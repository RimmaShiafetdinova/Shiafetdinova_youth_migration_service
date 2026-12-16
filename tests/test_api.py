"""Контракт API: health, version, успешный прогноз, ошибки ввода, журнал."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "test-v1"}


def test_version_has_lineage(client):
    body = client.get("/version").json()
    assert body["model_version"] == "test-v1"
    assert body["feature_set"] == "directions_gap_v2"
    assert {"data_version", "git_commit", "mlflow_run_id"} <= body.keys()


def test_predict_success(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in {"outflow", "stable", "inflow"}
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["model_version"] == "test-v1"
    assert len(body["request_id"]) == 12
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_low_economy_city_is_outflow(client):
    weak = {k: 30 for k in ["housing", "work", "finance"]} | {k: 50 for k in [
        "health", "education", "transport", "urban", "ecology", "safety", "social", "leisure", "family"]}
    assert client.post("/predict", json=weak).json()["predicted_class"] == "outflow"


def test_score_out_of_range_is_422(client, valid_payload):
    r = client.post("/predict", json=valid_payload | {"housing": 150})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error"
    assert body["detail"][0]["loc"][-1] == "housing"
    assert "150" not in json.dumps(body), "присланное значение не должно возвращаться в ответе"


def test_empty_body_does_not_call_model(client, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("модель не должна вызываться на пустом запросе")

    monkeypatch.setattr("app.model_store.predict_one", boom)
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", content=b"", headers={"Content-Type": "application/json"}).status_code == 422


def test_missing_field_and_extra_field(client, valid_payload):
    missing = dict(valid_payload)
    missing.pop("finance")
    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json=valid_payload | {"salary_rub": 90000}).status_code == 422


def test_nan_and_text_rejected(client, valid_payload):
    r = client.post("/predict", content=json.dumps(valid_payload).replace("40", "NaN", 1),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert client.post("/predict", json=valid_payload | {"health": "высокий"}).status_code == 422


def test_oversized_body_is_413(client, valid_payload):
    r = client.post("/predict", json=valid_payload | {"city": "x" * 10_000})
    assert r.status_code == 413
    assert r.json()["error"] == "payload_too_large"


def test_request_log_has_version_and_no_raw_input(client, settings, valid_payload):
    client.post("/predict", json=valid_payload | {"city": "Тестовый город"})
    client.post("/predict", json=valid_payload | {"work": -1})
    lines = [json.loads(x) for x in settings.log_path.read_text(encoding="utf-8").splitlines()]
    ok, bad = lines[-2], lines[-1]
    assert ok["status"] == 200 and ok["model_version"] == "test-v1" and ok["predicted_class"]
    assert bad["status"] == 422 and bad["error_type"] == "validation_error"
    assert "Тестовый город" not in settings.log_path.read_text(encoding="utf-8")


def test_service_without_model_returns_503(tmp_path):
    s = Settings(releases_dir=tmp_path / "empty", model_version=None, log_path=tmp_path / "r.jsonl",
                 log_level="INFO", max_body_bytes=4096)
    with TestClient(create_app(s)) as c:
        assert c.get("/health").status_code == 503
        r = c.post("/predict", json={k: 50 for k in [
            "housing", "work", "finance", "health", "education", "transport",
            "urban", "ecology", "safety", "social", "leisure", "family"]})
        assert r.status_code == 503
        assert "Traceback" not in r.text
