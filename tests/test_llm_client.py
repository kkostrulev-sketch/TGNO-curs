"""Тесты HTTP-клиента llama.cpp: per-request LoRA и разбор ответа /completion."""
from __future__ import annotations

import json
from typing import Any

import httpx

from inference.app.llm_client import LlamaCppClient


def _make_client(captured: list[dict[str, Any]], *, adapter_id: int = 0, adapter_scale: float = 1.0) -> LlamaCppClient:
    """Создаёт клиент с MockTransport, записывающий тела запросов в ``captured``."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "content": ' "оплата", "priority": "высокий", "sentiment": "негативный", '
                '"order_id": null, "product": null, "wants_refund": false}',
                "tokens_evaluated": 655,
                "tokens_predicted": 54,
                "stopped_eos": True,
                "timings": {"predicted_ms": 2450.5, "prompt_n": 655, "predicted_n": 54},
            },
        )

    http_client = httpx.Client(base_url="http://llm.test", transport=httpx.MockTransport(handler))
    return LlamaCppClient(
        "http://llm.test",
        http_client=http_client,
        adapter_id=adapter_id,
        adapter_scale=adapter_scale,
    )


def _complete(client: LlamaCppClient, *, use_lora: bool):
    return client.complete("prompt", max_new_tokens=96, use_lora=use_lora, cache_prompt=True)


def test_complete_finetuned_enables_request_lora() -> None:
    """Для дообученной модели адаптер включается с заданным id и scale."""
    captured: list[dict[str, Any]] = []
    client = _make_client(captured, adapter_id=1, adapter_scale=0.75)
    result = _complete(client, use_lora=True)

    assert len(captured) == 1
    assert captured[0]["lora"] == [{"id": 1, "scale": 0.75}]
    assert captured[0]["n_predict"] == 96
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["top_k"] == 1
    assert captured[0]["cache_prompt"] is True
    # Разбор ответа /completion.
    assert result.content.startswith(' "оплата"')
    assert result.prompt_tokens == 655
    assert result.output_tokens == 54
    assert result.generation_ms == 2450.5
    assert result.finish_reason == "eos"


def test_complete_base_disables_lora_explicitly() -> None:
    """Для базовой модели поле lora передаётся явно со scale=0.0.

    Если поле опустить, llama-server применит глобально загруженный адаптер
    (--lora) со scale 1.0, и базовая конфигурация станет дообученной.
    """
    captured: list[dict[str, Any]] = []
    client = _make_client(captured, adapter_id=0, adapter_scale=1.0)
    _complete(client, use_lora=False)

    assert len(captured) == 1
    assert "lora" in captured[0]
    assert captured[0]["lora"] == [{"id": 0, "scale": 0.0}]


def test_complete_without_eos_reports_length_finish_reason() -> None:
    """Остановка по лимиту токенов даёт finish_reason='length' и токены из timings."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "content": " обрезанный ответ",
                "stopped_limit": True,
                "timings": {"prompt_n": 512, "predicted_n": 96, "predicted_ms": 3000.0},
            },
        )

    client = LlamaCppClient(
        "http://llm.test",
        http_client=httpx.Client(base_url="http://llm.test", transport=httpx.MockTransport(handler)),
    )
    result = client.complete("prompt", max_new_tokens=96, use_lora=False)

    assert result.finish_reason == "length"
    assert result.prompt_tokens == 512
    assert result.output_tokens == 96
    assert result.generation_ms == 3000.0
    assert captured[0]["lora"] == [{"id": 0, "scale": 0.0}]
