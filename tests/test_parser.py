"""Тесты разбора и валидации ответа модели (``inference.app.parser``)."""
from __future__ import annotations

import json

import pytest

from inference.app.parser import (
    extract_json_object,
    normalize_order_id,
    normalize_product,
    normalize_record,
    normalize_wants_refund,
    parse_model_output,
    validate_record,
)


def test_extract_json_object_from_plain_text() -> None:
    obj, raw, error = extract_json_object('{"a": 1, "b": "да"}')
    assert obj == {"a": 1, "b": "да"}
    assert raw == '{"a": 1, "b": "да"}'
    assert error is None


def test_extract_json_object_skips_leading_explanation_and_code_fence() -> None:
    text = 'Вот ответ:\n```json\n{"category": "оплата", "note": "x } y"}\n```\nГотово.'
    obj, raw, error = extract_json_object(text)
    assert obj == {"category": "оплата", "note": "x } y"}
    assert raw == '{"category": "оплата", "note": "x } y"}'
    assert error is None


def test_extract_json_object_without_object_returns_error() -> None:
    obj, raw, error = extract_json_object("просто текст без json")
    assert obj is None and raw is None and error


def test_extract_json_object_unclosed_object_returns_error() -> None:
    obj, _, error = extract_json_object('{"category": "оплата"')
    assert obj is None
    assert error and "Незакрытый" in error


@pytest.mark.parametrize(
    ("broken", "fragment"),
    [
        ('{"category": "оплата",}', "Некорректный JSON"),
        ("{'category': 'оплата'}", "Некорректный JSON"),
        ('{"category": "оплата" "priority": "высокий"}', "Некорректный JSON"),
    ],
)
def test_extract_json_object_does_not_repair_syntax(broken: str, fragment: str) -> None:
    obj, raw, error = extract_json_object(broken)
    assert obj is None
    assert raw == broken
    assert error is not None and fragment in error


def test_extract_json_object_non_dict_json_is_error() -> None:
    obj, _, error = extract_json_object("[1, 2, 3]")
    assert obj is None
    assert error == "В ответе нет JSON-объекта"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ORD-123456", "ORD-123456"),
        ("ord-123456", "ORD-123456"),
        ("123456", "ORD-123456"),
        ("  №123456 ", "ORD-123456"),
        ("заказ 123456", "ORD-123456"),
        ("Заказ № 654321", "ORD-654321"),
        ("заявка-777888", "ORD-777888"),
        ("order: 123456", "ORD-123456"),
        ("ORD-12345", "ORD-12345"),  # не 6 цифр — не нормализуем, но оставляем строкой
        ("null", None),
        ("None", None),
        ("нет", None),
        ("", None),
        (None, None),
        (123456, "ORD-123456"),
        ("ORD-654321", "ORD-654321"),
    ],
)
def test_normalize_order_id(value: object, expected: object) -> None:
    assert normalize_order_id(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("смартфон", "смартфон"),
        ("Телефон", "смартфон"),
        ("умные часы", "умные_часы"),
        ("Умные-часы", "умные_часы"),
        ("Смарт-часы", "умные_часы"),
        ("наушники", "наушники"),
        ("планшет", "планшет"),
        ("телевизор", "телевизор"),
        ("ТВ", "телевизор"),
        ("ноутбук", "ноутбук"),
        ("null", None),
        ("нет", None),
        (None, None),
    ],
)
def test_normalize_product(value: object, expected: object) -> None:
    assert normalize_product(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        ("true", True),
        ("да", True),
        ("1", True),
        (1, True),
        ("false", False),
        ("нет", False),
        ("0", False),
        (0, False),
    ],
)
def test_normalize_wants_refund(value: object, expected: bool) -> None:
    assert normalize_wants_refund(value) is expected


def test_normalize_record_keeps_unknown_keys_and_does_not_fill_missing() -> None:
    record = normalize_record(
        {
            "category": "Техническая поддержка",
            "priority": " Высокий ",
            "sentiment": "негативный",
            "order_id": "318704",
            "product": "Телефон",
            "wants_refund": "да",
            "extra": 1,
        }
    )
    assert record == {
        "category": "техническая_поддержка",
        "priority": "высокий",
        "sentiment": "негативный",
        "order_id": "ORD-318704",
        "product": "смартфон",
        "wants_refund": True,
        "extra": 1,
    }


def test_validate_record_valid(sample_label: dict) -> None:
    missing, invalid = validate_record(sample_label)
    assert missing == [] and invalid == {}


def test_validate_record_missing_and_invalid(sample_label: dict) -> None:
    record = dict(sample_label)
    del record["product"]
    record["priority"] = "срочный"
    record["order_id"] = "ORD-12"
    record["wants_refund"] = "да"
    missing, invalid = validate_record(record)
    assert missing == ["product"]
    assert set(invalid) == {"priority", "order_id", "wants_refund"}


def test_parse_model_output_full_valid(sample_label: dict) -> None:
    raw = json.dumps(sample_label, ensure_ascii=False)
    result = parse_model_output(raw)
    assert result.json_valid is True
    assert result.schema_valid is True
    assert result.parsed == sample_label
    assert result.error is None
    assert result.missing_fields == []
    assert result.invalid_fields == {}


def test_parse_model_output_valid_json_but_schema_broken(sample_label: dict) -> None:
    broken = dict(sample_label)
    del broken["sentiment"]
    broken["category"] = "жалоба"
    result = parse_model_output(json.dumps(broken, ensure_ascii=False))
    assert result.json_valid is True
    assert result.schema_valid is False
    assert result.error is not None
    assert "sentiment" in result.missing_fields
    assert "category" in result.invalid_fields
    assert result.parsed is not None and result.parsed["category"] == "жалоба"


def test_parse_model_output_invalid_json() -> None:
    result = parse_model_output('{"category": "оплата",}')
    assert result.parsed is None
    assert result.json_valid is False
    assert result.schema_valid is False
    assert result.error
