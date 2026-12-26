"""Тесты метрик оценки качества (``eval.metrics``)."""
from __future__ import annotations

from typing import Any

import pytest

from eval.metrics import (
    FIELDS,
    evaluate_predictions,
    flatten_metrics,
    gold_pairs,
    pair_token,
    predicted_pairs,
    summarize_errors,
)

GOLD: dict[str, Any] = {
    "category": "оплата",
    "priority": "высокий",
    "sentiment": "негативный",
    "order_id": "ORD-318704",
    "product": None,
    "wants_refund": True,
}


def _row(
    label: dict[str, Any] | None = None,
    prediction: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "t-1",
        "label": label or dict(GOLD),
        "prediction": prediction,
        "json_valid": prediction is not None,
        "schema_valid": prediction is not None,
        "latency_ms": 1000.0,
        "prompt_tokens": 465,
        "output_tokens": 60,
        "error": None,
    }
    row.update(overrides)
    return row


def test_pair_tokens_and_sets() -> None:
    assert pair_token("product", None) == "product=null"
    assert pair_token("wants_refund", True) == "wants_refund=true"
    assert pair_token("category", "оплата") == 'category="оплата"'
    assert len(gold_pairs(GOLD)) == 6
    assert predicted_pairs(None) == set()
    # Отсутствующий ключ — не null.
    assert predicted_pairs({"category": "оплата"}) == {'category="оплата"'}


def test_evaluate_predictions_perfect() -> None:
    rows = [_row(prediction=dict(GOLD)) for _ in range(4)]
    result = evaluate_predictions(rows)
    assert result["n"] == 4
    assert result["micro_f1"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["exact_match"] == 1.0
    assert result["field_accuracy_mean"] == 1.0
    assert result["json_valid_rate"] == 1.0
    assert result["schema_valid_rate"] == 1.0
    assert result["counts"] == {"tp": 24, "fp": 0, "fn": 0, "exact_matches": 4}
    for field in FIELDS:
        assert result["fields"][field]["f1"] == 1.0
        assert result["fields"][field]["accuracy"] == 1.0


def test_evaluate_predictions_mixed_errors() -> None:
    wrong_priority = dict(GOLD)
    wrong_priority["category"] = "возврат"  # неверное значение enum
    wrong_priority_missing_product = dict(wrong_priority)
    del wrong_priority_missing_product["product"]  # пропущенный ключ

    rows = [
        _row(prediction=dict(GOLD)),
        _row(prediction=wrong_priority_missing_product, id="t-2"),
    ]
    result = evaluate_predictions(rows)
    # Всего 12 эталонных пар: 10 верных, 1 неверное значение (FP) и 2 пропуска (FN).
    assert result["counts"] == {"tp": 10, "fp": 1, "fn": 2, "exact_matches": 1}
    assert result["micro_precision"] == pytest.approx(10 / 11, abs=1e-4)
    assert result["micro_recall"] == pytest.approx(10 / 12, abs=1e-4)
    assert result["micro_f1"] == pytest.approx(20 / 23, abs=1e-4)
    assert result["exact_match"] == 0.5
    assert result["fields"]["category"]["f1"] == 0.5
    assert result["fields"]["category"]["accuracy"] == 0.5
    assert result["fields"]["category"]["precision"] == 0.5
    assert result["fields"]["category"]["recall"] == 0.5
    assert result["fields"]["product"]["recall"] == 0.5
    assert result["fields"]["product"]["precision"] == 1.0
    assert result["fields"]["priority"]["f1"] == 1.0
    assert result["fields"]["order_id"]["f1"] == 1.0
    assert result["field_accuracy_mean"] == pytest.approx((4 * 1.0 + 2 * 0.5) / 6, abs=1e-4)


def test_evaluate_predictions_invalid_json_gets_zero_tp() -> None:
    rows = [
        _row(prediction=dict(GOLD)),
        _row(prediction=None, json_valid=False, schema_valid=False, error="Некорректный JSON"),
    ]
    result = evaluate_predictions(rows)
    assert result["counts"]["tp"] == 6
    assert result["counts"]["fp"] == 0
    assert result["counts"]["fn"] == 6
    assert result["json_valid_rate"] == 0.5
    assert result["error_rate"] == 0.5
    # precision = 1.0, recall = 0.5 → F1 = 2/3.
    assert result["micro_f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["exact_match"] == 0.5


def test_bool_and_int_are_not_equal_and_null_vs_missing() -> None:
    pred_bool_int = dict(GOLD)
    pred_bool_int["wants_refund"] = 1  # int, не bool
    pred_bool_int["product"] = "null"  # строка вместо null
    result = evaluate_predictions([_row(prediction=pred_bool_int)])
    assert result["fields"]["wants_refund"]["accuracy"] == 0.0
    assert result["fields"]["product"]["accuracy"] == 0.0
    assert result["fields"]["category"]["accuracy"] == 1.0

    pred_all_null = {field: None for field in FIELDS}
    result_null = evaluate_predictions([_row(prediction=pred_all_null)])
    assert result_null["fields"]["product"]["accuracy"] == 1.0  # null == null
    assert result_null["fields"]["category"]["accuracy"] == 0.0
    assert result_null["fields"]["wants_refund"]["accuracy"] == 0.0
    assert result_null["counts"]["tp"] == 1


def test_extra_fields_are_ignored_in_pairs() -> None:
    pred = dict(GOLD)
    pred["extra"] = "лишнее"
    result = evaluate_predictions([_row(prediction=pred)])
    assert result["micro_f1"] == 1.0
    assert result["exact_match"] == 1.0


def test_latency_tokens_and_memory() -> None:
    rows = [
        _row(prediction=dict(GOLD), latency_ms=1000.0, output_tokens=50, prompt_tokens=400,
             llama_server_rss_mb=500.0, inference_rss_mb=80.0),
        _row(prediction=dict(GOLD), latency_ms=3000.0, output_tokens=70, prompt_tokens=400,
             llama_server_rss_mb=600.0, inference_rss_mb=90.0),
    ]
    result = evaluate_predictions(rows)
    assert result["latency_ms"] == {"mean": 2000.0, "p50": 2000.0, "p95": 2900.0, "max": 3000.0, "total": 4000.0}
    assert result["tokens"]["output_mean"] == 60.0
    assert result["tokens"]["output_total"] == 120
    assert result["tokens"]["prompt_mean"] == 400.0
    # 50/1с = 50; 70/3с = 23.33 → среднее 36.67
    assert result["tokens"]["tokens_per_second_mean"] == pytest.approx(36.67, abs=0.01)
    assert result["memory"]["llama_server_mean_mb"] == 550.0
    assert result["memory"]["llama_server_max_mb"] == 600.0
    assert result["memory"]["inference_mean_mb"] == 85.0
    assert result["memory"]["inference_max_mb"] == 90.0


def test_memory_without_samples_is_none() -> None:
    result = evaluate_predictions([_row(prediction=dict(GOLD))])
    assert result["memory"]["llama_server_mean_mb"] is None
    assert result["memory"]["inference_max_mb"] is None


def test_flatten_metrics_contains_expected_keys() -> None:
    result = evaluate_predictions([_row(prediction=dict(GOLD))])
    flat = flatten_metrics(result)
    for key in (
        "micro_f1",
        "macro_f1",
        "exact_match",
        "json_valid_rate",
        "schema_valid_rate",
        "latency_mean_ms",
        "latency_p95_ms",
        "output_tokens_mean",
        "tokens_per_second_mean",
    ):
        assert key in flat and isinstance(flat[key], float)
    for field in FIELDS:
        assert f"field_{field}_f1" in flat
        assert f"field_{field}_accuracy" in flat
    assert "memory_llama_server_mean_mb" not in flat  # None не попадает в плоские метрики


def test_summarize_errors_lists_only_mismatches() -> None:
    bad = dict(GOLD)
    bad["category"] = "доставка"
    rows = [
        _row(prediction=dict(GOLD), id="ok"),
        _row(prediction=bad, id="bad"),
        _row(prediction=None, json_valid=False, error="Некорректный JSON", id="broken"),
    ]
    problems = summarize_errors(rows)
    assert [p["id"] for p in problems] == ["bad", "broken"]
    assert problems[0]["diffs"]["category"] == {"gold": "оплата", "pred": "доставка"}
    assert len(problems[0]["diffs"]) == 1  # product=null совпал и в дифф не попал
    assert problems[1]["diffs"]["product"] == {"gold": None, "pred": "<missing>"}
    assert len(problems[1]["diffs"]) == 6
    assert problems[1]["error"] == "Некорректный JSON"


def test_evaluate_predictions_empty_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_predictions([])
