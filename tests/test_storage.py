"""Тесты слоя хранения и расчёта метрик (``storage``)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from storage.metrics import percentile, summarize_requests
from storage.repository import (
    count_requests,
    delete_requests,
    fetch_metric_rows,
    get_request,
    init_db,
    insert_request,
    list_requests,
)


def _record(request_id: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": request_id,
        "source": "ui",
        "input_text": "тест",
        "model_variant": "finetuned",
        "prompt_mode": "zero",
        "json_valid": True,
        "schema_valid": True,
        "latency_ms": 100.0,
        "input_tokens": 50,
        "output_tokens": 20,
        "parsed_json": {"category": "оплата"},
        "category": "оплата",
        "wants_refund": True,
    }
    base.update(overrides)
    return base


def test_insert_get_and_json_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    insert_request(db, _record("r1"))
    row = get_request(db, "r1")
    assert row is not None
    assert row["request_id"] == "r1"
    assert row["parsed_json"] == {"category": "оплата"}
    assert row["json_valid"] is True and row["schema_valid"] is True
    assert row["wants_refund"] is True
    assert row["source"] == "ui"
    assert row["created_at"].endswith("Z")
    assert get_request(db, "missing") is None


def test_insert_filters_unknown_fields(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    request_id = insert_request(db, _record("r-unknown", unknown_column="x", another=1))
    assert request_id == "r-unknown"
    assert get_request(db, "r-unknown") is not None


def test_insert_generates_request_id(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    record = _record("x")
    record.pop("request_id")
    new_id = insert_request(db, record)
    assert new_id and get_request(db, new_id) is not None


def test_list_requests_hides_eval_by_default_and_filters(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    insert_request(db, _record("ui-1"))
    insert_request(db, _record("ui-2", model_variant="base"))
    insert_request(db, _record("eval-1", source="eval", prompt_mode="few"))
    insert_request(db, _record("smoke-1", source="smoke"))

    default_items = list_requests(db)
    assert [item["request_id"] for item in default_items] == ["smoke-1", "ui-2", "ui-1"]

    with_eval = list_requests(db, include_eval=True, limit=10)
    assert len(with_eval) == 4

    only_base = list_requests(db, model_variant="base")
    assert [item["request_id"] for item in only_base] == ["ui-2"]

    only_few = list_requests(db, prompt_mode="few", include_eval=True)
    assert [item["request_id"] for item in only_few] == ["eval-1"]

    limited = list_requests(db, limit=1, offset=1)
    assert [item["request_id"] for item in limited] == ["ui-2"]


def test_count_requests_and_delete(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    insert_request(db, _record("ui-1"))
    insert_request(db, _record("eval-1", source="eval"))
    insert_request(db, _record("smoke-1", source="smoke"))
    assert count_requests(db) == 2
    assert count_requests(db, include_eval=True) == 3
    assert count_requests(db, source="eval") == 1

    deleted = delete_requests(db, sources=["eval", "smoke"])
    assert deleted == 2
    assert count_requests(db, include_eval=True) == 1
    assert delete_requests(db, sources=[]) == 0
    delete_requests(db)
    assert count_requests(db, include_eval=True) == 0


def test_fetch_metric_rows_filters_since_and_eval(tmp_path: Path) -> None:
    db = tmp_path / "service.db"
    insert_request(db, _record("old", created_at="2020-01-01T00:00:00.000Z"))
    insert_request(db, _record("new", created_at="2030-01-01T00:00:00.000Z"))
    insert_request(
        db,
        _record("eval", source="eval", created_at="2030-01-01T00:00:00.000Z"),
    )
    rows = fetch_metric_rows(db, since_iso="2025-01-01T00:00:00.000Z")
    assert [row["request_id"] for row in rows] == ["new"]
    rows_all = fetch_metric_rows(db, include_eval=True)
    assert [row["request_id"] for row in rows_all] == ["old", "new", "eval"]


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "service.db"
    init_db(db)
    init_db(db)
    assert db.exists()
    assert count_requests(db) == 0


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([], 50, 0.0),
        ([5.0], 95, 5.0),
        ([1.0, 2.0, 3.0, 4.0], 50, 2.5),
        ([1.0, 2.0, 3.0, 4.0], 0, 1.0),
        ([1.0, 2.0, 3.0, 4.0], 100, 4.0),
        ([10.0, 20.0, 30.0], 95, 29.0),
    ],
)
def test_percentile(values: list[float], q: float, expected: float) -> None:
    assert percentile(values, q) == pytest.approx(expected)


def test_percentile_rejects_bad_q() -> None:
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summarize_requests_aggregates() -> None:
    rows = [
        {
            "model_variant": "finetuned",
            "prompt_mode": "zero",
            "latency_ms": 1000.0,
            "output_tokens": 20,
            "input_tokens": 400,
            "json_valid": 1,
            "schema_valid": 1,
            "error": None,
        },
        {
            "model_variant": "finetuned",
            "prompt_mode": "zero",
            "latency_ms": 3000.0,
            "output_tokens": 30,
            "input_tokens": 400,
            "json_valid": 1,
            "schema_valid": 0,
            "error": None,
        },
        {
            "model_variant": "base",
            "prompt_mode": "few",
            "latency_ms": 2000.0,
            "output_tokens": 0,
            "input_tokens": 0,
            "json_valid": 0,
            "schema_valid": 0,
            "error": "timeout",
        },
    ]
    summary = summarize_requests(rows)
    assert summary["total_requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["failure_rate"] == pytest.approx(0.3333, abs=1e-4)
    assert summary["avg_latency_ms"] == 2000.0
    assert summary["p50_latency_ms"] == 2000.0
    assert summary["p95_latency_ms"] == 2900.0
    assert summary["max_latency_ms"] == 3000.0
    assert summary["input_tokens_total"] == 800
    assert summary["output_tokens_total"] == 50
    assert summary["output_tokens_mean"] == pytest.approx(16.67, abs=0.01)
    assert summary["json_valid_rate"] == pytest.approx(0.6667, abs=1e-4)
    assert summary["schema_valid_rate"] == pytest.approx(0.3333, abs=1e-4)
    # 20/1с = 20 ток/с, 30/3с = 10 ток/с, ошибочный запрос не учитывается.
    assert summary["tokens_per_second_mean"] == 15.0
    by_cfg = summary["by_config"]
    assert by_cfg["finetuned/zero"]["requests"] == 2
    assert by_cfg["finetuned/zero"]["avg_latency_ms"] == 2000.0
    assert by_cfg["finetuned/zero"]["output_tokens"] == 50
    assert by_cfg["base/few"] == {
        "requests": 1,
        "failures": 1,
        "avg_latency_ms": 2000.0,
        "output_tokens": 0,
    }


def test_summarize_requests_empty() -> None:
    summary = summarize_requests([])
    assert summary["total_requests"] == 0
    assert summary["failure_rate"] == 0.0
    assert summary["by_config"] == {}
