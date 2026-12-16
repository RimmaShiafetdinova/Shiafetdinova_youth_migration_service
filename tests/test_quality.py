"""Правила оценки качества: quality gate и eval-набор."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ymig.gate import check_gate

ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load((ROOT / "configs" / "gate.yaml").read_text(encoding="utf-8"))
GOOD = {"test_macro_f1": 0.86, "eval_accuracy": 0.82, "eval_invalid_rejected_share": 1.0}


def test_gate_passes_good_candidate_without_champion():
    assert check_gate(GOOD, RULES).passed


def test_gate_blocks_below_absolute_threshold():
    result = check_gate(GOOD | {"test_macro_f1": 0.69}, RULES)
    assert not result.passed
    assert not result.checks[0]["passed"]


def test_gate_blocks_regression_vs_champion():
    # 0.83 выше абсолютного порога, но хуже чемпиона 0.86 больше чем на допуск 0.02
    result = check_gate(GOOD | {"test_macro_f1": 0.83}, RULES, champion_metrics={"test_macro_f1": 0.86})
    assert not result.passed
    assert "champion" in result.checks[-1]["rule"] and not result.checks[-1]["passed"]


def test_gate_blocks_when_invalid_input_accepted():
    assert not check_gate(GOOD | {"eval_invalid_rejected_share": 0.8}, RULES).passed


def test_gate_blocks_missing_metric():
    assert not check_gate({"eval_accuracy": 0.9, "eval_invalid_rejected_share": 1.0}, RULES).passed


def test_eval_set_is_well_formed():
    cases = [json.loads(x) for x in (ROOT / "eval" / "eval_cases_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert 8 <= len(cases) <= 20
    assert len({c["id"] for c in cases}) == len(cases)
    assert {c["category"] for c in cases} == {"typical", "borderline", "invalid"}
    assert {c["expected"] for c in cases} <= {"outflow", "stable", "inflow", "reject"}
    assert all(c["expected"] == "reject" for c in cases if c["category"] == "invalid")


def test_eval_set_matches_declared_version():
    from ymig.data import file_sha256

    declared = (ROOT / "eval" / "VERSION.md").read_text(encoding="utf-8")
    assert file_sha256(ROOT / "eval" / "eval_cases_v1.jsonl") in declared, \
        "eval-набор изменился: заведите новую версию и обновите eval/VERSION.md"
