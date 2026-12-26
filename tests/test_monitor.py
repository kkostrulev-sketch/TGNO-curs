"""Тесты сервиса мониторинга (``monitor.app.main``)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from monitor.app.main import build_summary, create_app, render_prometheus
from storage.repository import insert_request


def _row(request_id: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "request_id": request_id,
        "source": "ui",
        "input_text": "текст",
        "model_variant": "finetuned",
        "prompt_mode": "zero",
        "latency_ms": 500.0,
        "input_tokens": 465,
        "output_tokens": 58,
        "json_valid": True,
        "schema_valid": True,
    }
    base.update(overrides)
    return base


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "service.db"


@pytest.fixture
def client(db_path: Path):
    app = create_app(db_path=db_path)
    with TestClient(app) as test_client:
        yield test_client


def test_health_degraded_without_database(client: TestClient, db_path: Path) -> None:
    body = client.get("/health").json()
    assert body["status"] == "degraded"
    assert body["db_exists"] is False
    assert body["db_size_bytes"] == 0
    assert body["db_path"] == str(db_path)
    assert body["detail"]


def test_summary_without_database_is_empty(client: TestClient) -> None:
    body = client.get("/metrics/summary").json()
    assert body["total_requests"] == 0
    assert body["database"]["exists"] is False
    assert body["by_config"] == {}
    assert body["generated_at"].endswith("Z")


def test_health_ok_and_summary_after_requests(client: TestClient, db_path: Path) -> None:
    insert_request(db_path, _row("r1", latency_ms=1000.0))
    insert_request(db_path, _row("r2", model_variant="base", prompt_mode="few", latency_ms=3000.0))
    insert_request(
        db_path,
        _row("r3", prompt_mode="few", latency_ms=2000.0, json_valid=False, schema_valid=False, error="timeout"),
    )
    insert_request(db_path, _row("e1", source="eval", latency_ms=999.0))

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["db_exists"] is True and health["db_size_bytes"] > 0

    body = client.get("/metrics/summary").json()
    assert body["total_requests"] == 3  # eval скрыт
    assert body["failed_requests"] == 1
    assert body["successful_requests"] == 2
    assert body["failure_rate"] == pytest.approx(0.3333, abs=1e-4)
    assert body["avg_latency_ms"] == 2000.0
    assert body["p50_latency_ms"] == 2000.0
    assert body["p95_latency_ms"] == 2900.0
    assert body["output_tokens_total"] == 174
    assert body["json_valid_rate"] == pytest.approx(0.6667, abs=1e-4)
    assert body["schema_valid_rate"] == pytest.approx(0.6667, abs=1e-4)
    assert body["database"]["exists"] is True
    assert body["database"]["size_bytes"] == health["db_size_bytes"]
    by_config = body["by_config"]
    assert set(by_config) == {"finetuned/zero", "base/few", "finetuned/few"}
    assert by_config["base/few"]["requests"] == 1
    assert by_config["finetuned/few"]["failures"] == 1

    with_eval = client.get("/metrics/summary", params={"include_eval": "true"}).json()
    assert with_eval["total_requests"] == 4


def test_summary_window_filters_old_requests(client: TestClient, db_path: Path) -> None:
    insert_request(db_path, _row("old", created_at="2020-01-01T00:00:00.000Z"))
    insert_request(db_path, _row("new"))
    body = client.get("/metrics/summary", params={"window_minutes": 60}).json()
    assert body["total_requests"] == 1
    assert body["window_minutes"] == 60
    assert body["database"]["exists"] is True


def test_summary_window_validation(client: TestClient) -> None:
    assert client.get("/metrics/summary", params={"window_minutes": -1}).status_code == 422


def test_prometheus_endpoint(client: TestClient, db_path: Path) -> None:
    insert_request(db_path, _row("r1"))
    insert_request(db_path, _row("r2", model_variant="base", latency_ms=1500.0, output_tokens=40))
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    assert "# TYPE support_requests_total gauge" in text
    assert "support_requests_total 2" in text
    assert "support_requests_failed_total 0" in text
    assert "support_request_latency_ms_avg 1000.0" in text
    assert 'support_requests_by_config{config="finetuned/zero"} 1' in text
    assert 'support_avg_latency_ms_by_config{config="base/zero"} 1500.0' in text
    # Каждая HELP/TYPE пара встречается один раз.
    assert text.count("# HELP support_requests_total ") == 1
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    for line in lines:
        assert line.startswith("support_")


def test_prometheus_include_eval_flag(client: TestClient, db_path: Path) -> None:
    insert_request(db_path, _row("r1"))
    insert_request(db_path, _row("e1", source="eval"))
    assert "support_requests_total 1" in client.get("/metrics").text
    assert "support_requests_total 2" in client.get("/metrics", params={"include_eval": "true"}).text


def test_render_prometheus_escapes_labels() -> None:
    summary = build_summary(Path("definitely-missing-dir") / "service.db")
    summary["by_config"] = {
        'weird "config"\\name': {
            "requests": 1,
            "failures": 0,
            "avg_latency_ms": 10.0,
            "output_tokens": 5,
        }
    }
    text = render_prometheus(summary)
    assert 'support_requests_by_config{config="weird \\"config\\"\\\\name"} 1' in text
