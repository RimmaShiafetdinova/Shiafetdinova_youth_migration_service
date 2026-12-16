"""Smoke-test работающего сервиса: /health, /version, один валидный и один невалидный запрос.

    python scripts/smoke_test.py --url http://127.0.0.1:8000 [--expect-version candidate-v2]

Код 0 — сервис жив и отвечает по контракту, 1 — нет.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

CITY = {
    "housing": 40, "work": 38, "finance": 42, "health": 55, "education": 60, "transport": 50,
    "urban": 52, "ecology": 58, "safety": 60, "social": 50, "leisure": 45, "family": 50,
}


def call(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def wait_ready(base: str, seconds: int) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if call(f"{base}/health")[0] == 200:
                return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    raise SystemExit(f"Сервис {base} не ответил за {seconds} с")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--expect-version", default=None)
    p.add_argument("--wait", type=int, default=30)
    args = p.parse_args()
    base = args.url.rstrip("/")
    wait_ready(base, args.wait)

    checks = []
    status, health = call(f"{base}/health")
    checks.append(("GET /health -> 200", status == 200 and health.get("status") == "ok"))
    status, version = call(f"{base}/version")
    checks.append(("GET /version -> 200", status == 200 and bool(version.get("model_version"))))
    if args.expect_version:
        checks.append((f"model_version == {args.expect_version}", version.get("model_version") == args.expect_version))
    status, pred = call(f"{base}/predict", CITY)
    checks.append(("POST /predict -> 200 с request_id и версией",
                   status == 200 and pred.get("predicted_class") in {"outflow", "stable", "inflow"}
                   and bool(pred.get("request_id")) and pred.get("model_version") == version.get("model_version")))
    status, _ = call(f"{base}/predict", CITY | {"work": 300})
    checks.append(("POST /predict с баллом 300 -> 422", status == 422))

    for name, ok in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
    print(f"model_version={version.get('model_version')} prediction={pred.get('predicted_class')}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
