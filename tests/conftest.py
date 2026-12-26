"""Общие фикстуры для тестов «Тикет-Разбор»."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_LABEL: dict[str, Any] = {
    "category": "оплата",
    "priority": "высокий",
    "sentiment": "негативный",
    "order_id": "ORD-318704",
    "product": None,
    "wants_refund": True,
}


def label_to_completion(label: dict[str, Any]) -> str:
    """Превращает эталонный словарь в «хвост» ответа после префикса ``{"category":``."""
    full = json.dumps(label, ensure_ascii=False)
    prefix = '{"category":'
    assert full.startswith(prefix)
    return full[len(prefix):]


@pytest.fixture
def sample_label() -> dict[str, Any]:
    """Эталонный пример ответа."""
    return dict(SAMPLE_LABEL)
