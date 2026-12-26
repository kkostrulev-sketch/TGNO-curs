"""Pydantic-схемы HTTP API инференса."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ModelVariant = Literal["finetuned", "base"]
SourceType = Literal["ui", "api", "eval", "smoke"]


class ExtractRequest(BaseModel):
    """Запрос на извлечение полей из обращения."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "С карты дважды списали деньги за заказ № 123456. Верните лишнее!",
                "model_variant": "finetuned",
                "prompt_mode": "zero",
                "source": "api",
            }
        }
    )

    text: str = Field(min_length=3, max_length=8000, description="Текст обращения клиента")
    model_variant: ModelVariant = Field(
        default="finetuned", description="finetuned — с LoRA-адаптером, base — базовая модель"
    )
    prompt_mode: Literal["zero", "few"] = Field(
        default="zero", description="zero-shot или few-shot (4 фиксированных примера в промпте)"
    )
    source: SourceType = Field(default="api", description="Источник запроса для мониторинга")
    max_new_tokens: int | None = Field(
        default=None, ge=16, le=256, description="Переопределить лимит новых токенов"
    )


class ExtractResponse(BaseModel):
    """Структурированный ответ сервиса."""

    request_id: str
    created_at: str
    model_variant: ModelVariant
    prompt_mode: Literal["zero", "few"]
    model: str
    adapter_applied: bool
    answer: dict[str, Any] | None
    raw_output: str
    json_valid: bool
    schema_valid: bool
    parse_error: str | None = None
    parse_warnings: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float
    generation_ms: float | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None
    fallback_used: bool = False
    generation: dict[str, Any] = Field(default_factory=dict)


class ConfigResponse(BaseModel):
    """Описание доступных режимов и схемы полей для интерфейса."""

    service: str
    version: str
    model_base: str
    model_finetuned: str
    adapter_loaded: bool
    adapter_error: str | None = None
    variants: list[dict[str, str]]
    prompt_modes: list[dict[str, str]]
    fields: dict[str, list[str] | str]
    defaults: dict[str, Any]


class HealthResponse(BaseModel):
    """Ответ проверки работоспособности."""

    status: Literal["ok", "degraded"]
    service: str
    llm_ready: bool
    llm_base_url: str
    model: str
    adapter_loaded: bool
    db_path: str
    detail: str | None = None
