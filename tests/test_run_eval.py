"""Тесты скрипта оценки eval/run_eval.py: сборка метрик и полный прогон без сети."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from eval import run_eval

GOLD = {
    "category": "оплата",
    "priority": "высокий",
    "sentiment": "негативный",
    "order_id": "ORD-318704",
    "product": None,
    "wants_refund": True,
}
GOLD_2 = {
    "category": "доставка",
    "priority": "средний",
    "sentiment": "нейтральный",
    "order_id": None,
    "product": "планшет",
    "wants_refund": False,
}
TEST_ROWS = [
    {"id": "t-1", "text": "Дважды списали деньги за заказ 318704, верните!", "label": GOLD, "difficulty": "medium"},
    {"id": "t-2", "text": "Где мой планшет? Заказ не пришёл.", "label": GOLD_2, "difficulty": "easy"},
]


class _FakeResponse:
    """Минимальный двойник httpx.Response для run_config."""

    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeClient:
    """Двойник httpx.Client, отвечающий заранее заданными ответами /extract."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, json: dict[str, Any]) -> _FakeResponse:  # noqa: A002
        self.calls.append((path, json))
        answer = self.answers[json["text"]]
        if isinstance(answer, _FakeResponse):
            return answer
        return _FakeResponse(
            200,
            {
                "answer": answer,
                "json_valid": True,
                "schema_valid": True,
                "model": "Qwen3-0.6B-Base-Q8_0+LoRA",
                "request_id": 1,
                "latency_ms": 123.4,
                "generation_ms": 100.0,
                "prompt_tokens": 465,
                "output_tokens": 42,
                "finish_reason": "eos",
            },
        )


def test_run_config_builds_label_and_metrics() -> None:
    """run_config добавляет label для metrics и сохраняет эталон в gold.

    Регрессия: eval.metrics.evaluate_predictions требует ключ ``label``, а
    записи предсказаний хранят эталон в ``gold``. До исправления прогон
    падал с KeyError: 'label' после первого же примера.
    """
    client = _FakeClient({TEST_ROWS[0]["text"]: dict(GOLD), TEST_ROWS[1]["text"]: dict(GOLD_2)})
    records, metrics = run_eval.run_config(client, "lora_zero", TEST_ROWS)  # type: ignore[arg-type]

    assert len(records) == 2
    assert records[0]["gold"] == GOLD
    assert "label" not in records[0]
    assert metrics["n"] == 2
    assert metrics["micro_f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["exact_match"] == 1.0
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["schema_valid_rate"] == 1.0
    assert metrics["error_rate"] == 0.0

    # Конфигурация lora_zero маппится в finetuned/zero и source=eval.
    assert all(call[0] == "/extract" for call in client.calls)
    assert client.calls[0][1] == {
        "text": TEST_ROWS[0]["text"],
        "model_variant": "finetuned",
        "prompt_mode": "zero",
        "source": "eval",
    }


def test_run_config_counts_http_error_as_missed_example() -> None:
    """HTTP-ошибка одного примера не роняет прогон, а снижает метрики."""
    client = _FakeClient(
        {
            TEST_ROWS[0]["text"]: dict(GOLD),
            TEST_ROWS[1]["text"]: _FakeResponse(500, {"detail": "llama.cpp недоступен"}),
        }
    )
    records, metrics = run_eval.run_config(client, "base_few", TEST_ROWS)  # type: ignore[arg-type]

    assert records[0]["error"] is None
    assert records[1]["error"] == "HTTP 500: llama.cpp недоступен"
    assert records[1]["prediction"] is None
    assert metrics["n"] == 2
    assert metrics["error_rate"] == 0.5
    assert metrics["json_valid_rate"] == 0.5
    # TP=6 (первый пример), FN=6 (второй без предсказания) → P=1, R=0.5, F1=0.6667.
    assert metrics["micro_f1"] == 0.6667
    assert metrics["exact_match"] == 0.5
    assert client.calls[0][1]["model_variant"] == "base"
    assert client.calls[0][1]["prompt_mode"] == "few"


def test_main_end_to_end_with_mock_transport(tmp_path: Path, monkeypatch) -> None:
    """main() проходит весь цикл: HTTP /health и /extract, файлы результатов."""
    test_path = tmp_path / "test.jsonl"
    test_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in TEST_ROWS) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "results"
    by_text = {row["text"]: row["label"] for row in TEST_ROWS}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "llm_ready": True, "adapter_loaded": True})
        if request.url.path == "/extract":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "answer": by_text[body["text"]],
                    "json_valid": True,
                    "schema_valid": True,
                    "model": "Qwen3-0.6B-Base-Q8_0+LoRA",
                    "latency_ms": 50.0,
                    "prompt_tokens": 465,
                    "output_tokens": 40,
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    original_client = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        run_eval.httpx,
        "Client",
        lambda *args, **kwargs: original_client(*args, transport=transport, **kwargs),
    )

    exit_code = run_eval.main(
        [
            "--inference-url", "http://inference.test",
            "--test-path", str(test_path),
            "--configs", "lora_few",
            "--output-dir", str(out_dir),
            "--no-mlflow",
        ]
    )

    assert exit_code == 0
    predictions = [
        json.loads(line)
        for line in (out_dir / "predictions_lora_few.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["id"] for row in predictions] == ["t-1", "t-2"]
    assert predictions[0]["gold"] == GOLD
    assert predictions[0]["prediction"] == GOLD

    payload = json.loads((out_dir / "eval_results.json").read_text(encoding="utf-8"))
    assert payload["n_examples"] == 2
    assert payload["configs"][0]["config"] == "lora_few"
    assert payload["configs"][0]["metrics"]["micro_f1"] == 1.0
    assert (out_dir / "eval_results.csv").exists()
    assert (out_dir / "eval_chart.png").exists()
