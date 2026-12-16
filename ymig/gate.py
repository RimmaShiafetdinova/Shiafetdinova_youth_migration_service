"""Quality gate: решение о выпуске по заранее объявленным правилам."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class GateResult:
    passed: bool
    checks: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def check_gate(metrics: dict, rules: dict, champion_metrics: dict | None = None) -> GateResult:
    """Проверяет три правила.

    1. Абсолютный минимум главной метрики на отложенной выборке.
    2. Минимум точности на версионированном eval-наборе и все невалидные случаи отклонены.
    3. Нет регрессии относительно текущей выпущенной версии больше допуска.
    """
    checks: list[dict] = []

    main = rules["main_metric"]
    value = metrics.get(main)
    checks.append({
        "rule": f"{main} >= {rules['min_main_metric']}",
        "value": value,
        "passed": value is not None and value >= rules["min_main_metric"],
    })

    eval_acc = metrics.get("eval_accuracy")
    checks.append({
        "rule": f"eval_accuracy >= {rules['min_eval_accuracy']}",
        "value": eval_acc,
        "passed": eval_acc is not None and eval_acc >= rules["min_eval_accuracy"],
    })

    rejected = metrics.get("eval_invalid_rejected_share")
    checks.append({
        "rule": "eval_invalid_rejected_share == 1.0",
        "value": rejected,
        "passed": rejected == 1.0,
    })

    if champion_metrics and champion_metrics.get(main) is not None:
        floor = round(champion_metrics[main] - rules["max_regression"], 4)
        checks.append({
            "rule": f"{main} >= champion - {rules['max_regression']} ({floor})",
            "value": value,
            "passed": value is not None and value >= floor,
        })
    else:
        checks.append({"rule": "no champion yet: regression check skipped", "value": None, "passed": True})

    return GateResult(passed=all(c["passed"] for c in checks), checks=checks)
