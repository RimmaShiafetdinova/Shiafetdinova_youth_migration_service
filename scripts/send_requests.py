"""Отправляет в сервис пачку запросов (города из обучающей выборки + плохие вводы),
чтобы наполнить журнал для сводки. Только для демонстрации мониторинга.

    python scripts/send_requests.py --url http://127.0.0.1:8000 --n 40
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["housing", "work", "finance", "health", "education", "transport",
        "urban", "ecology", "safety", "social", "leisure", "family"]


def post(url: str, body: bytes) -> int:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    import pandas as pd

    cities = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    codes: dict[int, int] = {}
    for i in range(args.n):
        row = cities.iloc[i % len(cities)]
        payload = {k: float(row[k]) for k in KEYS}
        if i % 10 == 9:  # каждый десятый — некорректный ввод
            payload[rng.choice(KEYS)] = rng.choice([150, -3, "много"])
        code = post(f"{args.url.rstrip('/')}/predict", json.dumps(payload).encode())
        codes[code] = codes.get(code, 0) + 1
    print(f"sent {args.n} requests: {codes}")


if __name__ == "__main__":
    main()
