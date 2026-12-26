"""FastAPI-приложение веб-интерфейса «Тикет-Разбор».

Компонент UI не импортирует код инференса, хранения или мониторинга: все
обращения к ним выполняются только по HTTP (``INFERENCE_URL`` и
``MONITOR_URL``). Браузер общается с этим приложением по same-origin
эндпоинтам ``/api/*``, а сервер UI проксирует запросы во внутренние сервисы.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger("ticket_extraction.ui")
SERVICE_NAME = "ticket-extraction-ui"
VERSION = "1.0.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _cors_headers() -> dict[str, str]:
    return {"Access-Control-Allow-Origin": "*"}


def create_app(
    inference_url: str | None = None,
    monitor_url: str | None = None,
    timeout_seconds: float | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Создаёт приложение UI; адреса сервисов берутся из env или аргументов."""
    inf_url = (inference_url or os.getenv("INFERENCE_URL", "http://127.0.0.1:8000")).rstrip("/")
    mon_url = (monitor_url or os.getenv("MONITOR_URL", "http://127.0.0.1:8001")).rstrip("/")
    timeout = float(timeout_seconds or os.getenv("UI_TIMEOUT_SECONDS", "130"))
    owns_client = http_client is None
    http = http_client or httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = http
        try:
            yield
        finally:
            if owns_client:
                await http.aclose()

    app = FastAPI(
        title="Тикет-Разбор — UI",
        description="Веб-интерфейс сервиса извлечения полей из обращений в поддержку.",
        version=VERSION,
        lifespan=lifespan,
    )
    app.state.inference_url = inf_url
    app.state.monitor_url = mon_url
    app.state.http = http

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Отдаёт одностраничный интерфейс."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        """Отдаёт иконку приложения."""
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    async def _call(
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        service: str,
    ) -> Any:
        """Выполняет HTTP-запрос к внутреннему сервису и нормализует ошибки."""
        try:
            response = await app.state.http.request(method, url, json=json_body, params=params)
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail={"service": service, "error": "Сервис не ответил вовремя (таймаут)"},
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail={"service": service, "error": f"Сервис недоступен: {type(exc).__name__}"},
            ) from exc
        if response.status_code >= 400:
            try:
                payload = response.json()
            except ValueError:
                payload = {"error": response.text[:400]}
            raise HTTPException(
                status_code=response.status_code,
                detail={"service": service, "upstream": payload},
            )
        try:
            return response.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail={"service": service, "error": "Некорректный JSON от внутреннего сервиса"},
            ) from exc

    @app.get("/api/health", tags=["ui"])
    async def health() -> dict[str, Any]:
        """Проверяет доступность UI, инференса и мониторинга (по HTTP)."""
        result: dict[str, Any] = {
            "service": SERVICE_NAME,
            "version": VERSION,
            "inference_url": inf_url,
            "monitor_url": mon_url,
            "inference": None,
            "monitor": None,
        }
        try:
            result["inference"] = await _call("GET", f"{inf_url}/health", service="inference")
        except HTTPException as exc:
            result["inference"] = {"status": "unreachable", "detail": exc.detail}
        try:
            result["monitor"] = await _call("GET", f"{mon_url}/health", service="monitor")
        except HTTPException as exc:
            result["monitor"] = {"status": "unreachable", "detail": exc.detail}
        ok = (
            isinstance(result["inference"], dict)
            and result["inference"].get("status") == "ok"
            and isinstance(result["monitor"], dict)
            and result["monitor"].get("status") == "ok"
        )
        result["status"] = "ok" if ok else "degraded"
        return result

    @app.get("/api/config", tags=["ui"])
    async def config() -> Any:
        """Проксирует конфигурацию инференса (доступные модели и режимы)."""
        return await _call("GET", f"{inf_url}/config", service="inference")

    @app.post("/api/extract", tags=["ui"])
    async def extract(request: Request) -> Any:
        """Проксирует запрос извлечения полей в сервис инференса."""
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Ожидался JSON в теле запроса") from exc
        if not isinstance(body, dict) or not str(body.get("text", "")).strip():
            raise HTTPException(status_code=422, detail="Поле text обязательно")
        payload = {
            "text": body["text"],
            "model_variant": body.get("model_variant", "finetuned"),
            "prompt_mode": body.get("prompt_mode", "zero"),
            "source": "ui",
        }
        logger.info(
            "UI -> inference: variant=%s mode=%s chars=%d",
            payload["model_variant"],
            payload["prompt_mode"],
            len(payload["text"]),
        )
        return await _call("POST", f"{inf_url}/extract", json_body=payload, service="inference")

    @app.get("/api/history", tags=["ui"])
    async def history(limit: int = Query(10, ge=1, le=50)) -> Any:
        """Проксирует последние записи журнала из инференса."""
        return await _call(
            "GET",
            f"{inf_url}/requests",
            params={"limit": limit, "include_eval": "false"},
            service="inference",
        )

    @app.get("/api/monitor/summary", tags=["ui"])
    async def monitor_summary(window_minutes: int = Query(0, ge=0, le=60 * 24 * 30)) -> Any:
        """Проксирует сводные метрики из сервиса мониторинга."""
        return await _call(
            "GET",
            f"{mon_url}/metrics/summary",
            params={"window_minutes": window_minutes, "include_eval": "false"},
            service="monitor",
        )

    @app.get("/api/monitor/prometheus", tags=["ui"])
    async def monitor_prometheus() -> Any:
        """Проксирует текстовый ответ Prometheus (для отладки/демонстрации)."""
        try:
            response = await app.state.http.get(f"{mon_url}/metrics")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Мониторинг недоступен: {exc}") from exc
        return JSONResponse({"text": response.text})

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Единый формат ошибок API UI."""
        detail = exc.detail
        if not isinstance(detail, dict):
            detail = {"error": str(detail)}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail})

    # Статика UI монтируется для каждого экземпляра приложения.
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


# Экземпляр для uvicorn (ui.app.main:app).
app = create_app()
