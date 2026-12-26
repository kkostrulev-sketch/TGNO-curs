"""HTTP-клиент к llama.cpp server (эндпоинты /completion, /health, /lora-adapters)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


class LLMError(RuntimeError):
    """Ошибка обращения к серверу модели (сеть, таймаут, некорректный ответ)."""


@dataclass
class LLMCompletion:
    """Результат одного вызова ``/completion``."""

    content: str
    prompt_tokens: int
    output_tokens: int
    generation_ms: float
    finish_reason: str
    raw: dict[str, Any]


class LlamaCppClient:
    """Тонкая обёртка над OpenAI-независимым API llama.cpp.

    LoRA-адаптер включается per-request полем ``lora``: это позволяет
    обслуживать базовую и дообученную конфигурации одним процессом без гонок
    при переключении глобального состояния. Важная деталь llama-server:
    загруженные через ``--lora`` адаптеры по умолчанию применяются ко всем
    запросам, поэтому для базовой конфигурации поле ``lora`` передаётся явно
    с ``scale=0.0`` (а не опускается).
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 110.0,
        adapter_id: int = 0,
        adapter_scale: float = 1.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.adapter_id = adapter_id
        self.adapter_scale = adapter_scale
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
        )

    def close(self) -> None:
        """Закрывает underlying HTTP-клиент."""
        self._client.close()

    def health(self) -> bool:
        """Проверяет готовность llama.cpp server (``GET /health``)."""
        try:
            response = self._client.get("/health", timeout=3.0)
            if response.status_code != 200:
                return False
            payload = response.json()
            return payload.get("status") in {"ok", "no slot available"}
        except (httpx.HTTPError, ValueError):
            return False

    def lora_adapters(self) -> list[dict[str, Any]]:
        """Возвращает список загруженных LoRA-адаптеров (``GET /lora-adapters``)."""
        try:
            response = self._client.get("/lora-adapters", timeout=5.0)
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, list) else []
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"Не удалось получить список LoRA-адаптеров: {exc}") from exc

    def adapter_loaded(self) -> tuple[bool, str | None]:
        """Проверяет, что адаптер с нужным id реально загружен в llama-server."""
        try:
            adapters = self.lora_adapters()
        except LLMError as exc:
            return False, str(exc)
        for adapter in adapters:
            if int(adapter.get("id", -1)) == self.adapter_id:
                return True, None
        if not adapters:
            return False, (
                "llama-server запущен без LoRA-адаптера (--lora); "
                "дообученная конфигурация недоступна, базовая работает"
            )
        return False, f"Адаптер с id={self.adapter_id} не найден среди {adapters}"

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        use_lora: bool,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        repeat_penalty: float = 1.05,
        cache_prompt: bool = False,
    ) -> LLMCompletion:
        """Вызывает ``POST /completion`` и возвращает текст и статистику генерации.

        ``temperature=0`` и ``top_k=1`` дают жадную декодировку — это важно для
        воспроизводимости сравнения конфигураций на тестовом наборе.

        Поле ``lora`` передаётся всегда: ``scale = adapter_scale`` для
        дообученной модели и ``scale = 0.0`` для базовой. Если поле не
        передать, llama-server применит глобально загруженные адаптеры
        (``--lora``) со scale 1.0, и базовая конфигурация фактически окажется
        дообученной.
        """
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "min_p": 0.0,
            "repeat_penalty": float(repeat_penalty),
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "cache_prompt": bool(cache_prompt),
            "stream": False,
            "stop": ["\n\n", "\nОбращение:", "\nОтвет"],
        }
        payload["lora"] = [
            {
                "id": int(self.adapter_id),
                "scale": float(self.adapter_scale) if use_lora else 0.0,
            }
        ]

        started = time.perf_counter()
        try:
            response = self._client.post("/completion", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"llama.cpp не ответил за {self.timeout_seconds:.0f} с (таймаут)"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Сетевая ошибка при обращении к llama.cpp: {exc}") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if response.status_code != 200:
            snippet = response.text[:300].replace("\n", " ")
            raise LLMError(f"llama.cpp вернул HTTP {response.status_code}: {snippet}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("llama.cpp вернул не-JSON ответ") from exc

        timings = data.get("timings") or {}
        content = data.get("content")
        if content is None:
            raise LLMError("В ответе llama.cpp нет поля content")

        prompt_tokens = int(
            data.get("tokens_evaluated")
            or timings.get("prompt_n")
            or data.get("tokens_cached")
            or 0
        )
        output_tokens = int(data.get("tokens_predicted") or timings.get("predicted_n") or 0)
        generation_ms = timings.get("predicted_ms")
        if generation_ms is None:
            generation_ms = elapsed_ms
        generation_ms = float(generation_ms)

        if data.get("stopped_eos"):
            finish_reason = "eos"
        elif data.get("stopped_limit"):
            finish_reason = "length"
        elif data.get("stopped_word") or data.get("stop"):
            finish_reason = "stop"
        else:
            finish_reason = "unknown"

        return LLMCompletion(
            content=str(content),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            generation_ms=generation_ms,
            finish_reason=finish_reason,
            raw=data,
        )
