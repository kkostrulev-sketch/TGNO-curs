"""FastAPI-сервис инференса «Тикет-Разбор».

Отвечает за:
* сборку промпта (zero-shot / few-shot) из ``prompts.py``;
* вызов llama.cpp server (базовая модель или базовая + LoRA-адаптер);
* разбор и валидацию JSON-ответа модели;
* журналирование запроса, ответа, времени и токенов в SQLite.

Модуль не зависит от UI и мониторинга: взаимодействие только по HTTP/через БД.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from storage.repository import (
    count_requests,
    get_request,
    init_db,
    insert_request,
    list_requests,
    utc_now_iso,
)

from .config import Settings
from .llm_client import LlamaCppClient, LLMError
from .parser import parse_model_output
from .prompts import (
    ANSWER_PREFIX,
    CATEGORIES,
    FEW_SHOT_EXAMPLES,
    FIELDS,
    PRIORITIES,
    PRODUCTS,
    SENTIMENTS,
    build_prompt,
)
from .schemas import (
    ConfigResponse,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
)

logger = logging.getLogger("ticket_extraction.inference")
SERVICE_NAME = "ticket-extraction-inference"
VERSION = "1.0.0"


def _field_column(parsed: dict[str, Any] | None, key: str) -> Any:
    """Извлекает значение поля для отдельной колонки журнала."""
    if not parsed or key not in parsed:
        return None
    value = parsed[key]
    if key == "wants_refund":
        return value if isinstance(value, bool) else None
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return str(value)


def create_app(
    settings: Settings | None = None,
    llm_client: LlamaCppClient | None = None,
) -> FastAPI:
    """Создаёт приложение FastAPI.

    Параметры ``settings`` и ``llm_client`` позволяют подменять конфигурацию
    и клиента модели в тестах без запуска llama.cpp.
    """
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.db_path = cfg.db_path
        init_db(cfg.db_path)
        owns_client = llm_client is None
        app.state.llm = llm_client or LlamaCppClient(
            cfg.llm_base_url,
            timeout_seconds=cfg.llm_timeout_seconds,
            adapter_id=cfg.adapter_id,
            adapter_scale=cfg.adapter_scale,
        )
        logger.info(
            "Inference started: llm=%s db=%s adapter_id=%s",
            cfg.llm_base_url,
            cfg.db_path,
            cfg.adapter_id,
        )
        try:
            yield
        finally:
            if owns_client:
                app.state.llm.close()

    app = FastAPI(
        title="Тикет-Разбор — Inference API",
        description=(
            "Структурированное извлечение полей из обращений в поддержку. "
            "Сравнивает базовую Qwen3-0.6B-Base и модель с LoRA-адаптером "
            "в режимах zero-shot и few-shot."
        ),
        version=VERSION,
        lifespan=lifespan,
    )

    def llm() -> LlamaCppClient:
        return app.state.llm

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Проверка доступности сервиса и llama.cpp (не блокирует старт)."""
        ready = llm().health()
        adapters_ok, adapter_note = llm().adapter_loaded()
        return HealthResponse(
            status="ok" if ready else "degraded",
            service=SERVICE_NAME,
            llm_ready=ready,
            llm_base_url=cfg.llm_base_url,
            model=cfg.base_model_name,
            adapter_loaded=adapters_ok,
            db_path=str(cfg.db_path),
            detail=None if ready else "llama.cpp server недоступен",
        )

    @app.get("/config", response_model=ConfigResponse, tags=["service"])
    def config() -> ConfigResponse:
        """Возвращает доступные конфигурации и схему полей для UI."""
        adapters_ok, adapter_note = llm().adapter_loaded()
        variants = [
            {
                "id": "finetuned",
                "title": "Дообученная (LoRA)",
                "description": f"{cfg.finetuned_model_name}: базовая модель + LoRA-адаптер",
                "available": "true" if adapters_ok else "false",
            },
            {
                "id": "base",
                "title": "Базовая",
                "description": f"{cfg.base_model_name}: без адаптера",
                "available": "true",
            },
        ]
        return ConfigResponse(
            service=SERVICE_NAME,
            version=VERSION,
            model_base=cfg.base_model_name,
            model_finetuned=cfg.finetuned_model_name,
            adapter_loaded=adapters_ok,
            adapter_error=adapter_note,
            variants=variants,
            prompt_modes=[
                {"id": "zero", "title": "Zero-shot", "description": "Только инструкция и обращение"},
                {
                    "id": "few",
                    "title": "Few-shot",
                    "description": f"{len(FEW_SHOT_EXAMPLES)} примера в промпте",
                },
            ],
            fields={
                "category": list(CATEGORIES),
                "priority": list(PRIORITIES),
                "sentiment": list(SENTIMENTS),
                "order_id": "ORD-123456 или null",
                "product": list(PRODUCTS),
                "wants_refund": "true / false",
            },
            defaults={
                "model_variant": "finetuned" if adapters_ok else "base",
                "prompt_mode": "zero",
                "max_new_tokens": cfg.max_new_tokens,
                "keys_order": list(FIELDS),
            },
        )

    @app.post("/extract", response_model=ExtractResponse, tags=["extraction"])
    def extract(payload: ExtractRequest, request: Request) -> ExtractResponse:
        """Извлекает структурированные поля из обращения и пишет запрос в журнал."""
        text = payload.text.strip()
        if len(text) < 3:
            raise HTTPException(status_code=422, detail="Текст обращения слишком короткий")
        if len(text) > cfg.max_input_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Текст длиннее {cfg.max_input_chars} символов",
            )

        request_id = uuid.uuid4().hex
        created_at = utc_now_iso()
        started = time.perf_counter()
        model_name = cfg.model_name_for(payload.model_variant)
        use_lora = payload.model_variant == "finetuned"
        max_new_tokens = payload.max_new_tokens or cfg.max_new_tokens
        client_ip = request.client.host if request.client else None
        base_record: dict[str, Any] = {
            "request_id": request_id,
            "created_at": created_at,
            "source": payload.source,
            "endpoint": "/extract",
            "input_text": text,
            "model_variant": payload.model_variant,
            "prompt_mode": payload.prompt_mode,
            "model_id": model_name,
            "client_ip": client_ip,
        }

        # Если запрошен дообученный вариант, убеждаемся, что адаптер загружен.
        if use_lora:
            adapter_ok, adapter_note = llm().adapter_loaded()
            if not adapter_ok:
                error = adapter_note or "LoRA-адаптер не загружен в llama-server"
                latency_ms = (time.perf_counter() - started) * 1000.0
                insert_request(
                    app.state.db_path,
                    {
                        **base_record,
                        "latency_ms": round(latency_ms, 2),
                        "error": error,
                        "json_valid": False,
                        "schema_valid": False,
                    },
                )
                raise HTTPException(
                    status_code=503,
                    detail={"error": error, "request_id": request_id, "latency_ms": round(latency_ms, 2)},
                )

        prompt = build_prompt(text, payload.prompt_mode)
        try:
            completion = llm().complete(
                prompt,
                max_new_tokens=max_new_tokens,
                use_lora=use_lora,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                repeat_penalty=cfg.repeat_penalty,
                cache_prompt=cfg.cache_prompt,
            )
        except LLMError as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            error = str(exc)
            insert_request(
                app.state.db_path,
                {
                    **base_record,
                    "latency_ms": round(latency_ms, 2),
                    "error": error,
                    "json_valid": False,
                    "schema_valid": False,
                },
            )
            logger.warning("LLM error for request %s: %s", request_id, error)
            raise HTTPException(
                status_code=502,
                detail={"error": error, "request_id": request_id, "latency_ms": round(latency_ms, 2)},
            ) from exc

        # Префикс промпта уже содержит '{"category":' — приклеиваем его к ответу.
        raw_output = ANSWER_PREFIX + completion.content
        parsed = parse_model_output(raw_output)
        latency_ms = (time.perf_counter() - started) * 1000.0
        values = parsed.parsed or {}

        insert_request(
            app.state.db_path,
            {
                **base_record,
                "raw_output": raw_output,
                "parsed_json": parsed.parsed,
                "json_valid": parsed.json_valid,
                "schema_valid": parsed.schema_valid,
                "category": _field_column(parsed.parsed, "category"),
                "priority": _field_column(parsed.parsed, "priority"),
                "sentiment": _field_column(parsed.parsed, "sentiment"),
                "order_id": _field_column(parsed.parsed, "order_id"),
                "product": _field_column(parsed.parsed, "product"),
                "wants_refund": _field_column(parsed.parsed, "wants_refund"),
                "input_tokens": completion.prompt_tokens,
                "output_tokens": completion.output_tokens,
                "latency_ms": round(latency_ms, 2),
                "generation_ms": round(completion.generation_ms, 2),
                "finish_reason": completion.finish_reason,
                "error": parsed.error,
            },
        )

        logger.info(
            "request=%s variant=%s mode=%s latency_ms=%.1f out_tokens=%d json_valid=%s schema_valid=%s",
            request_id,
            payload.model_variant,
            payload.prompt_mode,
            latency_ms,
            completion.output_tokens,
            parsed.json_valid,
            parsed.schema_valid,
        )

        return ExtractResponse(
            request_id=request_id,
            created_at=created_at,
            model_variant=payload.model_variant,
            prompt_mode=payload.prompt_mode,
            model=model_name,
            adapter_applied=use_lora,
            answer=parsed.parsed,
            raw_output=raw_output,
            json_valid=parsed.json_valid,
            schema_valid=parsed.schema_valid,
            parse_error=parsed.error,
            parse_warnings={
                "missing_fields": parsed.missing_fields,
                "invalid_fields": [str(k) for k in parsed.invalid_fields],
            },
            latency_ms=round(latency_ms, 2),
            generation_ms=round(completion.generation_ms, 2),
            prompt_tokens=completion.prompt_tokens,
            output_tokens=completion.output_tokens,
            finish_reason=completion.finish_reason,
            fallback_used=False,
            generation={
                "temperature": cfg.temperature,
                "top_k": cfg.top_k,
                "top_p": cfg.top_p,
                "repeat_penalty": cfg.repeat_penalty,
                "max_new_tokens": max_new_tokens,
                "cache_prompt": cfg.cache_prompt,
            },
        )

    @app.get("/requests", tags=["service"])
    def read_requests(
        limit: int = 20,
        offset: int = 0,
        include_eval: bool = False,
        model_variant: str | None = None,
        prompt_mode: str | None = None,
    ) -> dict[str, Any]:
        """Последние записи журнала (для панели истории в UI)."""
        items = list_requests(
            app.state.db_path,
            limit=limit,
            offset=offset,
            include_eval=include_eval,
            model_variant=model_variant,
            prompt_mode=prompt_mode,
        )
        total = count_requests(app.state.db_path, include_eval=include_eval)
        return {"total": total, "limit": max(1, min(int(limit), 200)), "offset": max(0, int(offset)), "items": items}

    @app.get("/requests/{request_id}", tags=["service"])
    def read_request(request_id: str) -> dict[str, Any]:
        """Возвращает сохранённую запись журнала по идентификатору запроса."""
        row = get_request(app.state.db_path, request_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Запрос не найден")
        return row

    return app


# Экземпляр для uvicorn (inference.app.main:app).
app = create_app()
