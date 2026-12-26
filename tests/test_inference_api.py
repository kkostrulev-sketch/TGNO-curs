"""Тесты HTTP API инференса с подменённым клиентом llama.cpp."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from inference.app.config import Settings
from inference.app.llm_client import LLMCompletion, LLMError
from inference.app.main import create_app
from tests.conftest import label_to_completion


class StubLLM:
    """Управляемый двойник ``LlamaCppClient`` для тестов API."""

    def __init__(self) -> None:
        self.ready = True
        self.adapter_ok = True
        self.adapter_note: str | None = None
        self.completion_content = ""
        self.error: LLMError | None = None
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def health(self) -> bool:
        return self.ready

    def adapter_loaded(self) -> tuple[bool, str | None]:
        return self.adapter_ok, self.adapter_note

    def complete(self, prompt: str, **kwargs: Any) -> LLMCompletion:
        self.calls.append({"prompt": prompt, **kwargs})
        if self.error is not None:
            raise self.error
        return LLMCompletion(
            content=self.completion_content,
            prompt_tokens=465,
            output_tokens=57,
            generation_ms=1234.5,
            finish_reason="eos",
            raw={},
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def stub_llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def api(tmp_path: Path, stub_llm: StubLLM):
    settings = Settings(
        llm_base_url="http://llm.test:8081",
        db_path=tmp_path / "service.db",
        temperature=0.0,
        top_k=1,
    )
    app = create_app(settings=settings, llm_client=stub_llm)
    with TestClient(app) as client:
        yield client, stub_llm, tmp_path / "service.db"


def test_health_ok(api) -> None:
    client, stub, _ = api
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_ready"] is True
    assert body["adapter_loaded"] is True
    assert body["model"] == "Qwen3-0.6B-Base-Q8_0"


def test_health_degraded_when_llm_down(api) -> None:
    client, stub, _ = api
    stub.ready = False
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["llm_ready"] is False
    assert body["detail"]


def test_config_lists_variants_modes_and_fields(api) -> None:
    client, _, _ = api
    body = client.get("/config").json()
    assert [v["id"] for v in body["variants"]] == ["finetuned", "base"]
    assert all(v["available"] == "true" for v in body["variants"])
    assert [m["id"] for m in body["prompt_modes"]] == ["zero", "few"]
    assert body["fields"]["category"] == [
        "оплата",
        "доставка",
        "возврат",
        "техническая_поддержка",
        "аккаунт",
    ]
    assert body["defaults"]["model_variant"] == "finetuned"
    assert body["defaults"]["keys_order"] == [
        "category",
        "priority",
        "sentiment",
        "order_id",
        "product",
        "wants_refund",
    ]


def test_config_marks_finetuned_unavailable_without_adapter(api) -> None:
    client, stub, _ = api
    stub.adapter_ok = False
    stub.adapter_note = "нет адаптера"
    body = client.get("/config").json()
    variants = {v["id"]: v for v in body["variants"]}
    assert variants["finetuned"]["available"] == "false"
    assert variants["base"]["available"] == "true"
    assert body["adapter_loaded"] is False
    assert body["adapter_error"] == "нет адаптера"
    assert body["defaults"]["model_variant"] == "base"


def test_extract_finetuned_success_and_logging(api, sample_label: dict) -> None:
    client, stub, db_path = api
    stub.completion_content = label_to_completion(sample_label)
    response = client.post(
        "/extract",
        json={
            "text": "С меня дважды списали деньги за заказ 318704. Верните лишнее!",
            "model_variant": "finetuned",
            "prompt_mode": "zero",
            "source": "ui",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == sample_label
    assert body["json_valid"] is True and body["schema_valid"] is True
    assert body["model_variant"] == "finetuned"
    assert body["model"] == "Qwen3-0.6B-Base-Q8_0+LoRA"
    assert body["adapter_applied"] is True
    assert body["raw_output"].startswith('{"category":')
    assert body["prompt_tokens"] == 465 and body["output_tokens"] == 57
    assert body["latency_ms"] >= 0 and body["generation_ms"] == 1234.5
    assert body["finish_reason"] == "eos"
    assert body["generation"]["temperature"] == 0.0
    assert body["generation"]["top_k"] == 1
    assert body["generation"]["max_new_tokens"] == 96

    call = stub.calls[-1]
    assert call["use_lora"] is True
    assert call["temperature"] == 0.0 and call["top_k"] == 1
    assert call["prompt"].endswith('{"category":')
    assert "318704" in call["prompt"]

    saved = client.get(f"/requests/{body['request_id']}").json()
    assert saved["request_id"] == body["request_id"]
    assert saved["category"] == "оплата"
    assert saved["order_id"] == "ORD-318704"
    assert saved["wants_refund"] is True
    assert saved["parsed_json"] == sample_label
    assert saved["json_valid"] is True and saved["schema_valid"] is True
    assert saved["source"] == "ui"


def test_extract_base_does_not_use_lora(api, sample_label: dict) -> None:
    client, stub, _ = api
    stub.completion_content = label_to_completion(sample_label)
    body = client.post(
        "/extract",
        json={
            "text": "Тестовое обращение про оплату заказа 318704",
            "model_variant": "base",
            "prompt_mode": "few",
        },
    ).json()
    assert body["adapter_applied"] is False
    assert body["model"] == "Qwen3-0.6B-Base-Q8_0"
    call = stub.calls[-1]
    assert call["use_lora"] is False
    assert call["prompt"].count("Обращение:") == 5  # 4 примера few-shot + запрос
    assert body["model_variant"] == "base" and body["prompt_mode"] == "few"


def test_extract_invalid_json_is_logged_but_returns_200(api) -> None:
    client, stub, _ = api
    stub.completion_content = ' "оплата", "priority": "высокий"'
    response = client.post("/extract", json={"text": "Оплата не проходит, помогите"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] is None
    assert body["json_valid"] is False and body["schema_valid"] is False
    assert body["parse_error"]
    assert body["raw_output"].startswith('{"category":')

    saved = client.get(f"/requests/{body['request_id']}").json()
    assert saved["json_valid"] is False
    assert saved["error"]
    assert saved["category"] is None


def test_extract_json_valid_but_bad_schema(api, sample_label: dict) -> None:
    client, stub, _ = api
    bad = dict(sample_label)
    bad["priority"] = "срочно"
    del bad["product"]
    stub.completion_content = label_to_completion(bad)
    body = client.post("/extract", json={"text": "Проверка неполной схемы ответа"}).json()
    assert body["json_valid"] is True
    assert body["schema_valid"] is False
    assert body["parse_warnings"]["missing_fields"] == ["product"]
    assert body["parse_warnings"]["invalid_fields"] == ["priority"]
    assert body["answer"]["priority"] == "срочно"


def test_extract_returns_503_when_adapter_missing(api) -> None:
    client, stub, _ = api
    stub.adapter_ok = False
    stub.adapter_note = "llama-server запущен без LoRA-адаптера"
    response = client.post(
        "/extract",
        json={"text": "Обращение к дообученной модели", "model_variant": "finetuned"},
    )
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "LoRA" in detail["error"]
    assert detail["request_id"]
    assert stub.calls == []

    # Неудачный запрос тоже попал в журнал.
    saved = client.get(f"/requests/{detail['request_id']}").json()
    assert saved["error"]
    assert saved["json_valid"] is False

    # Базовая модель при этом продолжает работать.
    stub.completion_content = (
        ' "доставка", "priority": "средний", "sentiment": "нейтральный", '
        '"order_id": null, "product": null, "wants_refund": false}'
    )
    ok = client.post(
        "/extract", json={"text": "Когда придёт заказ?", "model_variant": "base"}
    )
    assert ok.status_code == 200


def test_extract_returns_502_on_llm_error(api) -> None:
    client, stub, _ = api
    stub.error = LLMError("llama.cpp не ответил за 110 с (таймаут)")
    response = client.post("/extract", json={"text": "Обращение с таймаутом модели"})
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "таймаут" in detail["error"]
    saved = client.get(f"/requests/{detail['request_id']}").json()
    assert "таймаут" in saved["error"]


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "ab"},  # короче 3 символов
        {"text": "нормальный текст", "model_variant": "other"},
        {"text": "нормальный текст", "prompt_mode": "many"},
        {"text": "нормальный текст", "max_new_tokens": 5},
    ],
)
def test_extract_validation_errors(api, payload: dict) -> None:
    client, _, _ = api
    response = client.post("/extract", json=payload)
    assert response.status_code == 422


def test_extract_rejects_too_long_text(tmp_path: Path, stub_llm: StubLLM) -> None:
    settings = Settings(db_path=tmp_path / "service.db", max_input_chars=50)
    app = create_app(settings=settings, llm_client=stub_llm)
    with TestClient(app) as client:
        response = client.post("/extract", json={"text": "а" * 100})
    assert response.status_code == 422


def test_requests_list_hides_eval(api, sample_label: dict) -> None:
    client, stub, _ = api
    stub.completion_content = label_to_completion(sample_label)
    for source in ("ui", "api", "eval"):
        assert (
            client.post(
                "/extract",
                json={"text": f"Текст обращения ({source})", "source": source},
            ).status_code
            == 200
        )
    body = client.get("/requests").json()
    assert body["total"] == 2
    assert [item["source"] for item in body["items"]] == ["api", "ui"]
    with_eval = client.get("/requests", params={"include_eval": "true"}).json()
    assert with_eval["total"] == 3
    assert client.get("/requests/missing").status_code == 404
