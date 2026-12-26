"""FastAPI-сервис мониторинга «Тикет-Разбор».

Отдельный выделенный компонент: читает журнал запросов из SQLite (его пишет
сервис инференса) и отдаёт агрегированные метрики в JSON и формате Prometheus.
Сервис ничего не пишет в БД и не зависит от кода инференса/UI.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Query, Response
from pydantic import BaseModel, Field

from storage.metrics import summarize_requests
from storage.repository import default_db_path, fetch_metric_rows

logger = logging.getLogger("ticket_extraction.monitor")
SERVICE_NAME = "ticket-extraction-monitor"
VERSION = "1.0.0"

Settings_Type = dict[str, Any]


class HealthResponse(BaseModel):
    """Ответ проверки работоспособности сервиса мониторинга."""

    status: Literal["ok", "degraded"]
    service: str = SERVICE_NAME
    version: str = VERSION
    db_path: str
    db_exists: bool
    db_size_bytes: int = 0
    detail: str | None = None


class DatabaseInfo(BaseModel):
    """Сведения о файле журнала."""

    path: str
    exists: bool
    size_bytes: int = 0


class MetricsSummary(BaseModel):
    """Сводка по журналу запросов (по умолчанию без eval-прогонов)."""

    generated_at: str
    window_minutes: int = 0
    include_eval: bool = False
    database: DatabaseInfo
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    failure_rate: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    input_tokens_total: int = 0
    output_tokens_total: int = 0
    output_tokens_mean: float = 0.0
    tokens_per_second_mean: float = 0.0
    json_valid_rate: float = 0.0
    schema_valid_rate: float = 0.0
    by_config: dict[str, dict[str, float | int]] = Field(default_factory=dict)


def utc_now_iso() -> str:
    """Текущее UTC-время в формате ISO-8601 с миллисекундами и ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _db_info(db_path: Path) -> DatabaseInfo:
    exists = db_path.exists()
    size = db_path.stat().st_size if exists else 0
    return DatabaseInfo(path=str(db_path), exists=exists, size_bytes=size)


def build_summary(
    db_path: Path,
    *,
    window_minutes: int = 0,
    include_eval: bool = False,
) -> dict[str, Any]:
    """Собирает сводку метрик из SQLite; при отсутствии БД возвращает нули."""
    since_iso: str | None = None
    if window_minutes > 0:
        since = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
        since_iso = since.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    if db_path.exists():
        rows = fetch_metric_rows(db_path, include_eval=include_eval, since_iso=since_iso)
        summary = summarize_requests(rows)
    else:
        summary = summarize_requests([])

    summary.update(
        {
            "generated_at": utc_now_iso(),
            "window_minutes": window_minutes,
            "include_eval": include_eval,
            "database": _db_info(db_path).model_dump(),
        }
    )
    return summary


def _prom_label(value: str) -> str:
    """Экранирует значение метки Prometheus."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def render_prometheus(summary: dict[str, Any]) -> str:
    """Формирует текст метрик в формате Prometheus exposition 0.0.4.

    Все метрики — gauge: они пересчитываются из журнала на каждый scrape.
    """
    lines: list[str] = []

    def metric(name: str, help_text: str, value: float | int, labels: dict[str, str] | None = None) -> None:
        if not any(line.startswith(f"# HELP {name} ") for line in lines):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        if labels:
            rendered = ",".join(f'{k}="{_prom_label(str(v))}"' for k, v in labels.items())
            lines.append(f"{name}{{{rendered}}} {value}")
        else:
            lines.append(f"{name} {value}")

    metric("support_requests_total", "Количество запросов в журнале", summary["total_requests"])
    metric("support_requests_failed_total", "Количество запросов с ошибкой", summary["failed_requests"])
    metric("support_failure_rate", "Доля запросов с ошибкой", summary["failure_rate"])
    metric("support_request_latency_ms_avg", "Среднее время ответа, мс", summary["avg_latency_ms"])
    metric("support_request_latency_ms_p50", "Медианное время ответа, мс", summary["p50_latency_ms"])
    metric("support_request_latency_ms_p95", "95-й перцентиль времени ответа, мс", summary["p95_latency_ms"])
    metric("support_output_tokens_total", "Суммарно сгенерированных токенов", summary["output_tokens_total"])
    metric("support_output_tokens_mean", "Среднее число выходных токенов", summary["output_tokens_mean"])
    metric("support_json_valid_rate", "Доля валидных JSON-ответов", summary["json_valid_rate"])
    metric("support_schema_valid_rate", "Доля ответов, валидных по схеме", summary["schema_valid_rate"])
    metric("support_database_size_bytes", "Размер файла БД, байт", summary["database"]["size_bytes"])

    for config, bucket in summary.get("by_config", {}).items():
        labels = {"config": config}
        metric("support_requests_by_config", "Запросы по конфигурации", bucket["requests"], labels)
        metric("support_failures_by_config", "Ошибки по конфигурации", bucket["failures"], labels)
        metric("support_avg_latency_ms_by_config", "Средняя задержка по конфигурации", bucket["avg_latency_ms"], labels)
        metric("support_output_tokens_by_config", "Токены по конфигурации", bucket["output_tokens"], labels)

    return "\n".join(lines) + "\n"


def create_app(db_path: str | os.PathLike[str] | None = None) -> FastAPI:
    """Создаёт приложение мониторинга для указанной БД (по умолчанию из env)."""
    resolved_db = Path(db_path) if db_path is not None else default_db_path()

    app = FastAPI(
        title="Тикет-Разбор — Monitoring API",
        description=(
            "Живые метрики сервиса структурированного извлечения полей: "
            "запросы, задержки, отказы, токены, валидность JSON."
        ),
        version=VERSION,
    )

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Проверка доступности сервиса и наличия журнала."""
        info = _db_info(resolved_db)
        return HealthResponse(
            status="ok" if info.exists else "degraded",
            db_path=str(resolved_db),
            db_exists=info.exists,
            db_size_bytes=info.size_bytes,
            detail=None if info.exists else "Журнал запросов ещё не создан сервисом инференса",
        )

    @app.get("/metrics/summary", response_model=MetricsSummary, tags=["metrics"])
    def metrics_summary(
        window_minutes: int = Query(0, ge=0, le=60 * 24 * 30, description="Окно в минутах (0 = всё время)"),
        include_eval: bool = Query(False, description="Учитывать прогоны скрипта оценки"),
    ) -> dict[str, Any]:
        """Сводные метрики по журналу запросов."""
        summary = build_summary(resolved_db, window_minutes=window_minutes, include_eval=include_eval)
        logger.info("summary requested: total=%s", summary["total_requests"])
        return summary

    @app.get("/metrics", tags=["metrics"], response_class=Response)
    def metrics_prometheus(include_eval: bool = Query(False)) -> Response:
        """Метрики в текстовом формате Prometheus."""
        summary = build_summary(resolved_db, window_minutes=0, include_eval=include_eval)
        body = render_prometheus(summary)
        return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")

    return app


app = create_app()
