"""Собирает eval/eval_cases_v1.jsonl. Запускается один раз; результат хранится в Git.

Ожидаемый класс для валидных случаев считается по правилу генерации данных
без шума (ymig.synthetic.true_migration), поэтому он однозначен.
Не перезаписывайте v1: для изменений создайте eval_cases_v2.jsonl и опишите разницу в eval/VERSION.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ymig.features import DIRECTION_KEYS
from ymig.synthetic import to_class, true_migration

OUT = Path(__file__).with_name("eval_cases_v1.jsonl")


def flat(v: float) -> dict:
    return {k: v for k, v in zip(DIRECTION_KEYS, [v] * len(DIRECTION_KEYS))}


def make(**overrides) -> dict:
    base = flat(50.0)
    base.update(overrides)
    return base


VALID = [
    # typical: явные случаи
    ("t01", "typical", flat(35.0), "Все направления низкие"),
    ("t02", "typical", flat(70.0), "Все направления высокие"),
    ("t03", "typical", flat(50.0), "Все направления средние"),
    ("t04", "typical", make(housing=30, work=32, finance=35), "Слабые работа, доходы и жилье при средней среде"),
    ("t05", "typical", make(housing=72, work=70, finance=68, leisure=60), "Сильная экономика"),
    ("t06", "typical", make(ecology=80, safety=80, urban=75, family=78, social=70), "Хорошая среда при средней экономике"),
    # borderline: рядом с границами классов или сработавшая гипотеза H3
    ("b01", "borderline", make(work=44, finance=44, housing=46), "У самой границы оттока, но еще баланс"),
    ("b02", "borderline", make(work=58, finance=56, housing=56), "Чуть выше порога притока"),
    ("b03", "borderline", make(education=80, work=45), "Город-вуз: образование есть, работы нет"),
    ("b04", "borderline", make(education=75, work=60, finance=58, housing=55), "Вуз и работа одновременно"),
    ("b05", "borderline", make(leisure=85, urban=85, transport=80, housing=40, work=45), "Красивая среда, слабая экономика"),
]

INVALID = [
    ("i01", make(housing=120), "Балл больше 100"),
    ("i02", make(work=-5), "Отрицательный балл"),
    ("i03", {k: 50.0 for k in DIRECTION_KEYS if k != "finance"}, "Нет обязательного направления"),
    ("i04", make(health="высокий"), "Текст вместо числа"),
    ("i05", {**flat(50.0), "salary_rub": 90000}, "Лишнее поле, которого нет в схеме"),
]


def main() -> None:
    frame = pd.DataFrame([case[2] for case in VALID])[DIRECTION_KEYS]
    expected = to_class(true_migration(frame))
    lines = []
    for (cid, cat, payload, note), exp, m in zip(VALID, expected, true_migration(frame)):
        lines.append({"id": cid, "category": cat, "input": payload, "expected": str(exp),
                      "true_migration": round(float(m), 2), "note": note})
    for cid, payload, note in INVALID:
        lines.append({"id": cid, "category": "invalid", "input": payload, "expected": "reject", "note": note})
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
    print(f"written {len(lines)} cases to {OUT}")


if __name__ == "__main__":
    main()
