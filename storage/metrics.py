"""Живые метрики сервиса: задержки, отказы, токены, p95.

Чистые функции без зависимостей от веб-фреймворка; используются сервисом
мониторинга, тестами и (частично) скриптом оценки.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Линейно интерполированный перцентиль (как ``numpy.percentile``).

    Для пустого списка возвращает 0.0; ``q`` задаётся в диапазоне 0..100.
    """
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q должен быть в диапазоне 0..100")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (q / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


def summarize_requests(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Считает сводные метрики по строкам журнала запросов.

    Отказом считается запись с непустым ``error``. Задержка — полное время
    ответа инференса в миллисекундах (включая обращение к llama.cpp).
    """
    items = list(rows)
    total = len(items)
    latencies = [float(r.get("latency_ms") or 0.0) for r in items]
    failed = [r for r in items if r.get("error")]
    successful = total - len(failed)
    output_tokens = sum(int(r.get("output_tokens") or 0) for r in items)
    input_tokens = sum(int(r.get("input_tokens") or 0) for r in items)
    json_valid = sum(1 for r in items if r.get("json_valid"))
    schema_valid = sum(1 for r in items if r.get("schema_valid"))

    # Токены/с — по успешным запросам с ненулевой задержкой.
    tps_values = []
    for r in items:
        if r.get("error"):
            continue
        out_tok = int(r.get("output_tokens") or 0)
        lat_s = float(r.get("latency_ms") or 0.0) / 1000.0
        if out_tok > 0 and lat_s > 0:
            tps_values.append(out_tok / lat_s)

    by_config: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"requests": 0, "failures": 0, "latency_ms_sum": 0.0, "output_tokens": 0}
    )
    for r in items:
        key = f"{r.get('model_variant', 'unknown')}/{r.get('prompt_mode', 'unknown')}"
        bucket = by_config[key]
        bucket["requests"] += 1
        if r.get("error"):
            bucket["failures"] += 1
        bucket["latency_ms_sum"] += float(r.get("latency_ms") or 0.0)
        bucket["output_tokens"] += int(r.get("output_tokens") or 0)

    by_config_out = {
        key: {
            "requests": val["requests"],
            "failures": val["failures"],
            "avg_latency_ms": _round(val["latency_ms_sum"] / val["requests"])
            if val["requests"]
            else 0.0,
            "output_tokens": val["output_tokens"],
        }
        for key, val in sorted(by_config.items())
    }

    return {
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": len(failed),
        "failure_rate": _round(len(failed) / total, 4) if total else 0.0,
        "avg_latency_ms": _round(sum(latencies) / total) if total else 0.0,
        "p50_latency_ms": _round(percentile(latencies, 50)),
        "p95_latency_ms": _round(percentile(latencies, 95)),
        "max_latency_ms": _round(max(latencies)) if latencies else 0.0,
        "input_tokens_total": input_tokens,
        "output_tokens_total": output_tokens,
        "output_tokens_mean": _round(output_tokens / total) if total else 0.0,
        "tokens_per_second_mean": _round(
            sum(tps_values) / len(tps_values), 2
        )
        if tps_values
        else 0.0,
        "json_valid_rate": _round(json_valid / total, 4) if total else 0.0,
        "schema_valid_rate": _round(schema_valid / total, 4) if total else 0.0,
        "by_config": by_config_out,
    }
