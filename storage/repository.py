"""Репозиторий для журнала запросов/ответов сервиса (SQLite).

Компонент «Хранение» намеренно не зависит от FastAPI и модели: его можно
использовать из инференса, мониторинга, тестов и скрипта оценки. Каждое
обращение открывает короткое соединение (WAL + busy_timeout), поэтому
репозиторий безопасно использовать из нескольких процессов.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Поля, которые принимает insert_request; остальные игнорируются/добавляются по умолчанию.
_ALLOWED_INSERT_FIELDS = {
    "request_id",
    "created_at",
    "source",
    "endpoint",
    "input_text",
    "model_variant",
    "prompt_mode",
    "model_id",
    "raw_output",
    "parsed_json",
    "json_valid",
    "schema_valid",
    "category",
    "priority",
    "sentiment",
    "order_id",
    "product",
    "wants_refund",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "generation_ms",
    "finish_reason",
    "error",
    "client_ip",
}


def utc_now_iso() -> str:
    """Текущее время в UTC в формате ISO-8601 с суффиксом ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_db_path() -> Path:
    """Путь к БД из ``SERVICE_DB_PATH`` или ``data/runtime/service.db``."""
    raw = os.getenv("SERVICE_DB_PATH", "data/runtime/service.db")
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def connect(db_path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Открывает соединение с включёнными WAL, busy_timeout и row_factory."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str | os.PathLike[str]) -> Path:
    """Создаёт файл БД и схему, если их ещё нет. Идемпотентно."""
    path = Path(db_path)
    with connect(path) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    return path


def _prepare_value(key: str, value: Any) -> Any:
    """Приводит Python-значения к типам SQLite."""
    if key == "parsed_json" and value is not None and not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if key in {"json_valid", "schema_valid"}:
        return int(bool(value))
    if key == "wants_refund":
        if value is None:
            return None
        return int(bool(value))
    return value


def insert_request(db_path: str | os.PathLike[str], record: dict[str, Any]) -> str:
    """Сохраняет один запрос/ответ и возвращает ``request_id``.

    Обязательные поля: ``input_text``, ``model_variant``, ``prompt_mode``.
    ``request_id`` и ``created_at`` генерируются, если не переданы.
    """
    unknown = set(record) - _ALLOWED_INSERT_FIELDS
    if unknown:
        # Не падаем из-за служебных полей, но не позволяем им попасть в SQL.
        record = {k: v for k, v in record.items() if k in _ALLOWED_INSERT_FIELDS}
    data = dict(record)
    data.setdefault("request_id", uuid.uuid4().hex)
    data.setdefault("created_at", utc_now_iso())
    data.setdefault("source", "api")
    data.setdefault("endpoint", "/extract")

    # Для INSERT допускаем только колонки схемы.
    valid_columns = _ALLOWED_INSERT_FIELDS | {"created_at"}
    keys = [k for k in data if k in valid_columns]
    placeholders = ", ".join("?" for _ in keys)
    columns = ", ".join(keys)
    values = [_prepare_value(k, data[k]) for k in keys]

    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(f"INSERT INTO requests ({columns}) VALUES ({placeholders})", values)
    return str(data["request_id"])


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Преобразует строку SQLite в JSON-совместимый словарь."""
    item = dict(row)
    parsed = item.get("parsed_json")
    if isinstance(parsed, str) and parsed:
        try:
            item["parsed_json"] = json.loads(parsed)
        except json.JSONDecodeError:
            item["parsed_json"] = None
    else:
        item["parsed_json"] = None
    for flag in ("json_valid", "schema_valid"):
        if item.get(flag) is not None:
            item[flag] = bool(item[flag])
    if item.get("wants_refund") is not None:
        item["wants_refund"] = bool(item["wants_refund"])
    return item


def _source_filter(include_eval: bool, alias: str = "") -> str:
    prefix = f"{alias}." if alias else ""
    if include_eval:
        return ""
    return f" AND {prefix}source != 'eval'"


def get_request(
    db_path: str | os.PathLike[str],
    request_id: str,
    *,
    include_eval: bool = True,
) -> dict[str, Any] | None:
    """Возвращает запись по ``request_id`` или ``None``."""
    init_db(db_path)
    query = "SELECT * FROM requests WHERE request_id = ?"
    if not include_eval:
        query += " AND source != 'eval'"
    with connect(db_path) as conn:
        row = conn.execute(query, (request_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_requests(
    db_path: str | os.PathLike[str],
    *,
    limit: int = 20,
    offset: int = 0,
    include_eval: bool = False,
    model_variant: str | None = None,
    prompt_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Возвращает последние запросы (новые первыми) с фильтрами."""
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    init_db(db_path)
    where = ["1=1"]
    params: list[Any] = []
    if not include_eval:
        where.append("source != 'eval'")
    if model_variant:
        where.append("model_variant = ?")
        params.append(model_variant)
    if prompt_mode:
        where.append("prompt_mode = ?")
        params.append(prompt_mode)
    query = (
        "SELECT * FROM requests WHERE "
        + " AND ".join(where)
        + " ORDER BY id DESC LIMIT ? OFFSET ?"
    )
    params.extend([limit, offset])
    with connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def count_requests(
    db_path: str | os.PathLike[str],
    *,
    include_eval: bool = False,
    source: str | None = None,
) -> int:
    """Считает количество записей в журнале."""
    init_db(db_path)
    where = ["1=1"]
    params: list[Any] = []
    # Явный фильтр source='eval' разрешает посчитать eval-записи без include_eval.
    if not include_eval and source != "eval":
        where.append("source != 'eval'")
    if source:
        where.append("source = ?")
        params.append(source)
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM requests WHERE " + " AND ".join(where), params
        ).fetchone()
    return int(row["n"])


def fetch_metric_rows(
    db_path: str | os.PathLike[str],
    *,
    include_eval: bool = False,
    since_iso: str | None = None,
) -> list[dict[str, Any]]:
    """Возвращает облегчённые строки для расчёта метрик мониторинга."""
    init_db(db_path)
    where = ["1=1"]
    params: list[Any] = []
    if not include_eval:
        where.append("source != 'eval'")
    if since_iso:
        where.append("created_at >= ?")
        params.append(since_iso)
    query = (
        "SELECT request_id, created_at, source, model_variant, prompt_mode, "
        "latency_ms, generation_ms, input_tokens, output_tokens, json_valid, "
        "schema_valid, error FROM requests WHERE "
        + " AND ".join(where)
        + " ORDER BY id"
    )
    with connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def delete_requests(
    db_path: str | os.PathLike[str],
    *,
    sources: Iterable[str] | None = None,
) -> int:
    """Удаляет записи (все или только указанных ``sources``). Для тестов/демо."""
    init_db(db_path)
    with connect(db_path) as conn:
        if sources is None:
            cur = conn.execute("DELETE FROM requests")
        else:
            src = list(sources)
            if not src:
                return 0
            placeholders = ", ".join("?" for _ in src)
            cur = conn.execute(f"DELETE FROM requests WHERE source IN ({placeholders})", src)
        return int(cur.rowcount)
