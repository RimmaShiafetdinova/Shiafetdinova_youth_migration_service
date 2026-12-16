"""Сводка журнала запросов по версиям: объем, ошибки, время, доли классов.

    python scripts/log_summary.py [--log logs/requests.jsonl] [--out artifacts/monitoring/log_summary.json]

Пороги — configs/monitoring.yaml (раздел service). Код 1 — порог превышен.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def summarize(log_path: Path, rules: dict, train_shares: dict[str, dict] | None = None) -> dict:
    rows = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    df = df[df["path"] == "/predict"]
    out = {}
    for version, g in df.groupby("model_version"):
        ok = g[g["status"] == 200]
        server_err = g[g["status"] >= 500]
        shares = ok["predicted_class"].value_counts(normalize=True).round(3).to_dict() if len(ok) else {}
        item = {
            "requests": len(g),
            "ok": len(ok),
            "client_errors_4xx": int(((g["status"] >= 400) & (g["status"] < 500)).sum()),
            "server_errors_5xx": len(server_err),
            "error_share_5xx": round(len(server_err) / len(g), 4),
            "p50_ms": round(float(g["processing_ms"].quantile(0.5)), 2),
            "p95_ms": round(float(g["processing_ms"].quantile(0.95)), 2),
            "max_ms": round(float(g["processing_ms"].max()), 2),
            "mean_input_bytes": round(float(g["input_bytes"].mean()), 1),
            "class_shares": shares,
            "alerts": [],
        }
        if len(g) < rules["min_requests"]:
            item["alerts"].append(f"мало запросов ({len(g)} < {rules['min_requests']}): выводам не доверяем")
        if item["error_share_5xx"] > rules["max_error_share"]:
            item["alerts"].append(f"доля 5xx {item['error_share_5xx']} > {rules['max_error_share']}")
        if item["p95_ms"] > rules["max_p95_ms"]:
            item["alerts"].append(f"p95 {item['p95_ms']} мс > {rules['max_p95_ms']} мс")
        base = (train_shares or {}).get(version)
        if base and len(ok) >= rules["min_requests"]:
            for cls, share in base.items():
                shift = abs(shares.get(cls, 0) - share)
                if shift > rules["max_class_share_shift"]:
                    item["alerts"].append(f"доля класса {cls} сдвинулась на {round(shift, 3)}")
        out[str(version)] = item
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", default=str(ROOT / "logs" / "requests.jsonl"))
    p.add_argument("--out", default=str(ROOT / "artifacts" / "monitoring" / "log_summary.json"))
    args = p.parse_args()
    rules = yaml.safe_load((ROOT / "configs" / "monitoring.yaml").read_text(encoding="utf-8"))["service"]

    train_shares = {}
    manifest = ROOT / "data" / "processed" / "manifest.json"
    if manifest.exists():
        counts = json.loads(manifest.read_text(encoding="utf-8"))["label_counts"]
        total = sum(counts.values())
        shares = {k: v / total for k, v in counts.items()}
        for folder in (ROOT / "releases").glob("*/meta.json"):
            train_shares[json.loads(folder.read_text(encoding="utf-8"))["model_version"]] = shares

    summary = summarize(Path(args.log), rules, train_shares)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for version, s in summary.items():
        print(f"{version}: {s['requests']} запросов, 4xx={s['client_errors_4xx']}, 5xx={s['server_errors_5xx']}, "
              f"p50={s['p50_ms']} мс, p95={s['p95_ms']} мс, классы={s['class_shares']}")
        for a in s["alerts"]:
            print(f"  ALERT: {a}")
    sys.exit(1 if any(s["alerts"] for s in summary.values()) else 0)


if __name__ == "__main__":
    main()
