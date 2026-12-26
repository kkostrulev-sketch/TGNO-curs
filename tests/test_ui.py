"""Тесты UI: проксирование в инференс/мониторинг только по HTTP."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from inference.app.config import Settings
from inference.app.llm_client import LLMCompletion, LLMError
from inference.app.main import create_app as create_inference_app
from monitor.app.main import create_app as create_monitor_app
from tests.conftest import SAMPLE_LABEL, label_to_completion
from ui.app.main import create_app as create_ui_app


class StubLLM:
    """Двойник llama-клиента для сквозного теста UI → инференс."""

    def __init__(self) -> None:
        self.adapter_ok = True
        self.error: LLMError | None = None
        self.completion = label_to_completion(SAMPLE_LABEL)

    def health(self) -> bool:
        return True

    def adapter_loaded(self) -> tuple[bool, str | None]:
        return self.adapter_ok, None if self.adapter_ok else "адаптер не загружен"

    def complete(self, prompt: str, **kwargs: Any) -> LLMCompletion:
        if self.error is not None:
            raise self.error
        return LLMCompletion(
            content=self.completion,
            prompt_tokens=465,
            output_tokens=57,
            generation_ms=100.0,
            finish_reason="eos",
            raw={},
        )

    def close(self) -> None:
        pass


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[tuple[TestClient, StubLLM, dict[str, bool]]]:
    stub = StubLLM()
    db_path = tmp_path / "service.db"
    inference_app = create_inference_app(
        settings=Settings(db_path=db_path), llm_client=stub
    )
    monitor_app = create_monitor_app(db_path=db_path)
    flags = {"monitor_down": False, "slow": False, "include_content": True}

    with TestClient(inference_app) as inference_client, TestClient(monitor_app) as monitor_client:

        def handler(request: httpx.Request) -> httpx.Response:
            if flags["slow"]:
                time.sleep(0.35)
            if request.url.host == "inference.test":
                target = inference_client
            elif request.url.host == "monitor.test":
                if flags["monitor_down"]:
                    raise httpx.ConnectError("monitor refused", request=request)
                target = monitor_client
            else:  # pragma: no cover - защита от опечатки в тесте
                return httpx.Response(500, text="unknown host")
            raw_path = request.url.raw_path.decode("ascii")
            headers = {
                k: v for k, v in request.headers.items() if k.lower() == "content-type"
            }
            response = target.request(
                request.method,
                raw_path,
                content=request.content if request.content else None,
                headers=headers,
            )
            return httpx.Response(
                response.status_code,
                content=response.content,
                headers={"content-type": response.headers.get("content-type", "application/json")},
            )

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=10.0)
        ui_app = create_ui_app(
            inference_url="http://inference.test",
            monitor_url="http://monitor.test",
            http_client=http,
        )
        with TestClient(ui_app) as ui_client:
            yield ui_client, stub, flags


def test_index_page_and_static_assets(stack) -> None:
    client, _, _ = stack
    page = client.get("/")
    assert page.status_code == 200
    assert "Тикет-Разбор" in page.text
    assert "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    favicon = client.get("/favicon.ico")
    assert favicon.status_code == 200
    assert "svg" in favicon.headers["content-type"]


def test_hidden_attr_hides_result_empty_state(stack) -> None:
    """[hidden] должен скрывать .empty-state (у него авторский display:flex).

    Иначе после ответа модели заглушка «Здесь появится JSON.» остаётся на
    экране рядом с полями и сырым JSON. Также проверяем, что сравнение
    конфигураций заполняет карточку «Результат» сырым JSON.
    """
    client, _, _ = stack
    page = client.get("/").text
    assert 'id="result-empty"' in page
    assert 'id="raw-output"' in page
    assert 'data-sample="fraud"' in page
    css = " ".join(client.get("/static/styles.css").text.split())
    assert "[hidden] { display: none !important; }" in css
    js = client.get("/static/app.js").text
    assert "renderResult(preview.data)" in js


def test_health_ok(stack) -> None:
    client, _, _ = stack
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["inference_url"] == "http://inference.test"
    assert body["monitor_url"] == "http://monitor.test"
    assert body["inference"]["status"] == "ok"
    assert body["monitor"]["status"] == "ok"


def test_health_degraded_when_monitor_down(stack) -> None:
    client, _, flags = stack
    flags["monitor_down"] = True
    body = client.get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["monitor"]["status"] == "unreachable"
    assert body["monitor"]["detail"]["service"] == "monitor"
    assert body["inference"]["status"] == "ok"


def test_config_proxy(stack) -> None:
    client, _, _ = stack
    body = client.get("/api/config").json()
    assert body["defaults"]["model_variant"] == "finetuned"
    assert [m["id"] for m in body["prompt_modes"]] == ["zero", "few"]


def test_extract_proxy_and_history_and_monitor(stack) -> None:
    client, _, _ = stack
    response = client.post(
        "/api/extract",
        json={
            "text": "С меня дважды списали деньги за заказ 318704. Верните лишнее!",
            "model_variant": "finetuned",
            "prompt_mode": "few",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == SAMPLE_LABEL
    assert body["model_variant"] == "finetuned" and body["prompt_mode"] == "few"

    history = client.get("/api/history", params={"limit": 5}).json()
    assert history["total"] == 1
    assert history["items"][0]["request_id"] == body["request_id"]
    assert history["items"][0]["source"] == "ui"
    assert history["items"][0]["input_text"].startswith("С меня дважды")

    summary = client.get("/api/monitor/summary").json()
    assert summary["total_requests"] == 1
    assert summary["json_valid_rate"] == 1.0
    assert summary["by_config"]["finetuned/few"]["requests"] == 1

    prometheus = client.get("/api/monitor/prometheus").json()
    assert "support_requests_total 1" in prometheus["text"]


def test_extract_validation_errors(stack) -> None:
    client, _, _ = stack
    assert client.post("/api/extract", json={"text": "   "}).status_code == 422
    assert client.post("/api/extract", json={}).status_code == 422
    bad = client.post("/api/extract", content=b"not-json", headers={"content-type": "application/json"})
    assert bad.status_code == 400


def test_extract_propagates_inference_503_with_upstream_details(stack) -> None:
    client, stub, _ = stack
    stub.adapter_ok = False
    response = client.post(
        "/api/extract",
        json={"text": "Проверка без LoRA-адаптера", "model_variant": "finetuned"},
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["service"] == "inference"
    assert "адаптер" in detail["upstream"]["detail"]["error"]
    assert detail["upstream"]["detail"]["request_id"]


def test_extract_propagates_inference_502(stack) -> None:
    client, stub, _ = stack
    stub.error = LLMError("llama.cpp недоступен")
    response = client.post("/api/extract", json={"text": "Проверка ошибки llama.cpp"})
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["service"] == "inference"
    assert "llama.cpp" in detail["upstream"]["detail"]["error"]


def test_monitor_unavailable_gives_502(stack) -> None:
    client, _, flags = stack
    flags["monitor_down"] = True
    response = client.get("/api/monitor/summary")
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["service"] == "monitor"
    assert "Monitor" in detail["error"] or "Connect" in detail["error"]

    history = client.get("/api/history")
    assert history.status_code == 200  # инференс доступен независимо от мониторинга


def test_ui_timeout_returns_504() -> None:
    class TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

    http = httpx.AsyncClient(transport=TimeoutTransport())
    app = create_ui_app(
        inference_url="http://inference.test",
        monitor_url="http://monitor.test",
        timeout_seconds=0.05,
        http_client=http,
    )
    with TestClient(app) as client:
        response = client.get("/api/config")
    assert response.status_code == 504
    detail = response.json()["detail"]
    assert detail["service"] == "inference"
    assert "таймаут" in detail["error"].lower()

    with TestClient(app) as client:
        health = client.get("/api/health").json()
    assert health["status"] == "degraded"
    assert health["inference"]["status"] == "unreachable"
