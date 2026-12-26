"""Конфигурация сервиса инференса (читается из переменных окружения)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from storage.repository import default_db_path


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Настройки инференса и параметров генерации."""

    llm_base_url: str = "http://127.0.0.1:8081"
    llm_timeout_seconds: float = 110.0
    max_new_tokens: int = 96
    temperature: float = 0.0
    top_k: int = 1
    top_p: float = 1.0
    repeat_penalty: float = 1.05
    # Кэш KV-префикса llama.cpp: промпт (инструкция + few-shot) одинаков для всех
    # запросов, поэтому повторно обрабатывается только текст обращения.
    cache_prompt: bool = True
    db_path: Path = default_db_path()
    base_model_name: str = "Qwen3-0.6B-Base-Q8_0"
    finetuned_model_name: str = "Qwen3-0.6B-Base-Q8_0+LoRA"
    adapter_id: int = 0
    adapter_scale: float = 1.0
    max_input_chars: int = 4000

    @classmethod
    def from_env(cls) -> "Settings":
        """Собирает настройки из переменных окружения с безопасными дефолтами."""
        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8081").rstrip("/"),
            llm_timeout_seconds=_env_float("GEN_TIMEOUT_SECONDS", 110.0),
            max_new_tokens=_env_int("GEN_MAX_NEW_TOKENS", 96),
            temperature=_env_float("GEN_TEMPERATURE", 0.0),
            top_k=_env_int("GEN_TOP_K", 1),
            top_p=_env_float("GEN_TOP_P", 1.0),
            repeat_penalty=_env_float("GEN_REPEAT_PENALTY", 1.05),
            cache_prompt=os.getenv("GEN_CACHE_PROMPT", "true").lower() in {"1", "true", "yes", "on"},
            db_path=default_db_path(),
            base_model_name=os.getenv("BASE_MODEL_NAME", "Qwen3-0.6B-Base-Q8_0"),
            finetuned_model_name=os.getenv(
                "FINETUNED_MODEL_NAME", "Qwen3-0.6B-Base-Q8_0+LoRA"
            ),
            adapter_id=_env_int("LLM_ADAPTER_ID", 0),
            adapter_scale=_env_float("LLM_ADAPTER_SCALE", 1.0),
            max_input_chars=_env_int("MAX_INPUT_CHARS", 4000),
        )

    def model_name_for(self, variant: str) -> str:
        """Человекочитаемое имя модели для варианта ``finetuned``/``base``."""
        return self.finetuned_model_name if variant == "finetuned" else self.base_model_name
