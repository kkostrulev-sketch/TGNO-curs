"""Извлечение JSON из ответа модели и нормализация значений.

Модель отвечает текстом, поэтому сервис обязан:
1. найти в ответе первый корректный JSON-объект (без «ремонта» синтаксиса);
2. привести допустимые варианты записи к каноническому виду (например,
   ``123456`` → ``ORD-123456``, ``умные часы`` → ``умные_часы``);
3. проверить, что все поля присутствуют и входят в допустимые множества.

Синтаксически невалидный JSON не исправляется: это честно учитывается
метрикой ``json_valid_rate``.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .prompts import CATEGORIES, FIELDS, PRIORITIES, PRODUCTS, SENTIMENTS

_ORDER_RE = re.compile(r"^(?:(?:заказ|заявка|order|ord)[\s\-_№#:]*)?(\d{6})$", re.IGNORECASE)
_NULL_STRINGS = {"null", "none", "нет", "не указан", "не указано", "отсутствует", ""}
_TRUE_STRINGS = {"true", "да", "1", "yes"}
_FALSE_STRINGS = {"false", "нет", "0", "no"}

_PRODUCT_ALIASES = {
    "смартфон": "смартфон",
    "телефон": "смартфон",
    "ноутбук": "ноутбук",
    "наушники": "наушники",
    "умные_часы": "умные_часы",
    "умные часы": "умные_часы",
    "смарт-часы": "умные_часы",
    "смарт часы": "умные_часы",
    "планшет": "планшет",
    "телевизор": "телевизор",
    "тв": "телевизор",
}
_CATEGORY_ALIASES = {
    "техническая поддержка": "техническая_поддержка",
    "техподдержка": "техническая_поддержка",
    "техническая_поддержка": "техническая_поддержка",
}


@dataclass
class ParseResult:
    """Результат разбора ответа модели."""

    parsed: dict[str, Any] | None
    json_valid: bool
    schema_valid: bool
    raw_json_text: str | None = None
    error: str | None = None
    missing_fields: list[str] = field(default_factory=list)
    invalid_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Сериализует результат для JSON-ответа API и логов."""
        return asdict(self)


def _strip_code_fences(text: str) -> str:
    """Убирает обрамление ```json ... ```, если модель его добавила."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    # Снимаем первую строку-ограду и последнюю закрывающую ```
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _balanced_object(text: str, start: int) -> str | None:
    """Возвращает сбалансированный фрагмент ``{...}`` начиная с ``start``."""
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Находит первый JSON-объект в тексте.

    Возвращает тройку ``(объект, исходный_json_фрагмент, ошибка)``. Если
    ответ начинается с пояснений, берётся первый сбалансированный ``{...}``.
    Синтаксис не исправляется: лишние запятые и пропущенные кавычки приводят
    к ошибке.
    """
    if raw_text is None:
        return None, None, "Пустой ответ модели"
    cleaned = _strip_code_fences(raw_text)
    start = cleaned.find("{")
    if start == -1:
        return None, None, "В ответе нет JSON-объекта"

    candidate = _balanced_object(cleaned, start)
    if candidate is None:
        return None, None, "Незакрытый JSON-объект"

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, candidate, f"Некорректный JSON: {exc.msg} (позиция {exc.pos})"

    if not isinstance(obj, dict):
        return None, candidate, "JSON не является объектом"
    return obj, candidate, None


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().casefold() in _NULL_STRINGS


def normalize_order_id(value: Any) -> Any:
    """Приводит ``123456`` / ``ORD-123456`` к ``ORD-123456``; ``null`` — к ``None``."""
    if _is_empty(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        value = str(value)
    if isinstance(value, str):
        cleaned = value.strip().strip(".,;№#").strip()
        match = _ORDER_RE.match(cleaned)
        if match:
            return f"ORD-{match.group(1)}"
        return cleaned
    return value


def normalize_product(value: Any) -> Any:
    """Приводит название товара к каноническому значению или ``None``."""
    if _is_empty(value):
        return None
    if not isinstance(value, str):
        return value
    cleaned = value.strip().lower().replace("ё", "е")
    cleaned = re.sub(r"[\s\-]+", " ", cleaned)
    if cleaned in _PRODUCT_ALIASES:
        return _PRODUCT_ALIASES[cleaned]
    # На случай, если модель вернула значение с подчёркиванием вместо пробела.
    if cleaned.replace(" ", "_") in _PRODUCT_ALIASES:
        return _PRODUCT_ALIASES[cleaned.replace(" ", "_")]
    return value.strip()


def normalize_enum(value: Any, allowed: tuple[str, ...], aliases: dict[str, str] | None = None) -> Any:
    """Нормализует строковый enum (регистр, крайние пробелы, алиасы)."""
    if not isinstance(value, str):
        return value
    cleaned = value.strip().lower().replace("ё", "е")
    if aliases and cleaned in aliases:
        cleaned = aliases[cleaned]
    if cleaned in allowed:
        return cleaned
    return value.strip()


def normalize_wants_refund(value: Any) -> Any:
    """Приводит булево поле к ``bool``; нераспознанные значения оставляет как есть."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().casefold()
        if cleaned in _TRUE_STRINGS:
            return True
        if cleaned in _FALSE_STRINGS:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return value


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    """Нормализует известные поля, не удаляя лишние ключи и не подставляя пропуски."""
    result: dict[str, Any] = dict(record)
    if "category" in result:
        result["category"] = normalize_enum(result["category"], CATEGORIES, _CATEGORY_ALIASES)
    if "priority" in result:
        result["priority"] = normalize_enum(result["priority"], PRIORITIES)
    if "sentiment" in result:
        result["sentiment"] = normalize_enum(result["sentiment"], SENTIMENTS)
    if "order_id" in result:
        result["order_id"] = normalize_order_id(result["order_id"])
    if "product" in result:
        result["product"] = normalize_product(result["product"])
    if "wants_refund" in result:
        result["wants_refund"] = normalize_wants_refund(result["wants_refund"])
    return result


def validate_record(record: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Проверяет наличие и допустимость полей.

    Возвращает ``(missing_fields, invalid_fields)``. Пустые списки означают,
    что схема валидна.
    """
    missing = [name for name in FIELDS if name not in record]
    invalid: dict[str, Any] = {}
    if "category" in record and record["category"] not in CATEGORIES:
        invalid["category"] = record["category"]
    if "priority" in record and record["priority"] not in PRIORITIES:
        invalid["priority"] = record["priority"]
    if "sentiment" in record and record["sentiment"] not in SENTIMENTS:
        invalid["sentiment"] = record["sentiment"]
    if "order_id" in record:
        oid = record["order_id"]
        if oid is not None and not (isinstance(oid, str) and re.fullmatch(r"ORD-\d{6}", oid)):
            invalid["order_id"] = oid
    if "product" in record:
        product = record["product"]
        if product is not None and product not in PRODUCTS:
            invalid["product"] = product
    if "wants_refund" in record and not isinstance(record["wants_refund"], bool):
        invalid["wants_refund"] = record["wants_refund"]
    return missing, invalid


def parse_model_output(raw_text: str) -> ParseResult:
    """Полный конвейер разбора: извлечение JSON → нормализация → валидация.

    Если JSON не найден или синтаксически невалиден, ``parsed`` равен ``None``
    и обе метрики valid равны ``False``. Если JSON валиден, но часть полей
    отсутствует или содержит недопустимые значения, ``json_valid=True``,
    ``schema_valid=False``, а ``parsed`` содержит нормализованные доступные поля.
    """
    obj, json_text, error = extract_json_object(raw_text)
    if obj is None:
        return ParseResult(
            parsed=None,
            json_valid=False,
            schema_valid=False,
            raw_json_text=json_text,
            error=error,
        )

    normalized = normalize_record(obj)
    missing, invalid = validate_record(normalized)
    schema_valid = not missing and not invalid
    error_msg = None
    if not schema_valid:
        parts = []
        if missing:
            parts.append(f"нет полей: {', '.join(missing)}")
        if invalid:
            parts.append("недопустимые значения: " + ", ".join(sorted(invalid)))
        error_msg = "; ".join(parts)

    return ParseResult(
        parsed=normalized,
        json_valid=True,
        schema_valid=schema_valid,
        raw_json_text=json_text,
        error=error_msg,
        missing_fields=missing,
        invalid_fields=invalid,
    )
