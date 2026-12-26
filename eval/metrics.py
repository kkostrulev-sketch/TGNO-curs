"""Метрики качества извлечения полей (чистые функции, без зависимостей от API).

Основная метрика — field-level micro-F1 по парам ``поле=значение`` (включая
``null``). Она штрафует за пропущенные и лишние поля, неверные значения и
невалидный JSON (у такого ответа множество предсказанных пар пусто).
Дополнительно считаются macro-F1 по полям, exact match, точность по каждому
полю, валидность JSON/схемы, задержки и токены.
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from storage.metrics import percentile

FIELDS: tuple[str, ...] = (
    "category",
    "priority",
    "sentiment",
    "order_id",
    "product",
    "wants_refund",
)

# Сентинел «поля нет в ответе»: отличается от None (null — валидное значение).
_MISSING = object()


def pair_token(field: str, value: Any) -> str:
    """Каноническая пара ``поле=значение`` для micro-F1 (``null``/``true``/строки)."""
    return f"{field}={json.dumps(value, ensure_ascii=False)}"


def gold_pairs(label: dict[str, Any]) -> set[str]:
    """Множество эталонных пар ``поле=значение`` (ровно 6 пар)."""
    return {pair_token(field, label.get(field)) for field in FIELDS}


def predicted_pairs(record: dict[str, Any] | None) -> set[str]:
    """Множество предсказанных пар; отсутствующие ключи не считаются null-ом."""
    if not isinstance(record, dict):
        return set()
    return {pair_token(field, record[field]) for field in FIELDS if field in record}


def _value_equal(pred: Any, gold: Any) -> bool:
    """Точное сравнение значений с учётом типов (True != 1, None != 'null')."""
    if pred is _MISSING:
        return False
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(pred, bool) and isinstance(gold, bool) and pred == gold
    return type(pred) is type(gold) and pred == gold


def evaluate_predictions(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Считает все метрики по списку примеров.

    Каждый элемент ``rows`` содержит:
      * ``label`` — эталонный словарь из 6 полей;
      * ``prediction`` — разобранный ответ модели (``dict`` или ``None``);
      * ``json_valid``, ``schema_valid`` — флаги валидности;
      * ``latency_ms``, ``prompt_tokens``, ``output_tokens`` — телеметрия;
      * ``error`` — непустая строка, если запрос к сервису не удался.
    """
    n = len(rows)
    if n == 0:
        raise ValueError("Пустой список примеров")

    tp = fp = fn = 0
    exact_matches = 0
    json_valid_count = 0
    schema_valid_count = 0
    errors = 0

    per_field = {
        field: {"tp": 0, "fp": 0, "fn": 0, "correct": 0, "support_non_null": 0}
        for field in FIELDS
    }

    latencies: list[float] = []
    prompt_tokens: list[int] = []
    output_tokens: list[int] = []
    tps_values: list[float] = []

    for row in rows:
        label = row["label"]
        prediction = row.get("prediction")
        pred = prediction if isinstance(prediction, dict) else {}
        missing = not isinstance(prediction, dict)

        g_pairs = gold_pairs(label)
        p_pairs = predicted_pairs(prediction)
        tp += len(g_pairs & p_pairs)
        fp += len(p_pairs - g_pairs)
        fn += len(g_pairs - p_pairs)

        exact = not missing and all(
            field in pred and _value_equal(pred[field], label.get(field)) for field in FIELDS
        )
        exact_matches += int(exact)

        json_valid_count += int(bool(row.get("json_valid")))
        schema_valid_count += int(bool(row.get("schema_valid")))
        errors += int(bool(row.get("error")))

        for field in FIELDS:
            gold_value = label.get(field)
            pred_value = pred[field] if field in pred else _MISSING
            bucket = per_field[field]
            bucket["support_non_null"] += int(gold_value is not None)
            bucket["correct"] += int(_value_equal(pred_value, gold_value))
            # Для macro-F1 каждое поле — «класс»: совпадение значения = TP,
            # лишнее значение = FP, пропуск/несовпадение = FN.
            if _value_equal(pred_value, gold_value):
                bucket["tp"] += 1
            else:
                bucket["fn"] += 1
                if field in pred:
                    bucket["fp"] += 1

        latencies.append(float(row.get("latency_ms") or 0.0))
        out_tok = int(row.get("output_tokens") or 0)
        prompt_tok = int(row.get("prompt_tokens") or 0)
        output_tokens.append(out_tok)
        prompt_tokens.append(prompt_tok)
        if out_tok > 0 and latencies[-1] > 0 and not row.get("error"):
            tps_values.append(out_tok / (latencies[-1] / 1000.0))

    def _prf(tp_: int, fp_: int, fn_: int) -> tuple[float, float, float]:
        precision = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        recall = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    micro_p, micro_r, micro_f1 = _prf(tp, fp, fn)

    fields_report: dict[str, dict[str, float]] = {}
    for field in FIELDS:
        b = per_field[field]
        p, r, f1 = _prf(b["tp"], b["fp"], b["fn"])
        fields_report[field] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "accuracy": round(b["correct"] / n, 4),
            "support_non_null": b["support_non_null"],
        }
    macro_f1 = sum(v["f1"] for v in fields_report.values()) / len(FIELDS)
    field_accuracy_mean = sum(v["accuracy"] for v in fields_report.values()) / len(FIELDS)

    total_latency = sum(latencies)
    memory: dict[str, float | None] = {}
    for prefix in ("llama_server", "inference"):
        key = f"{prefix}_rss_mb"
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        memory[f"{prefix}_mean_mb"] = round(sum(vals) / len(vals), 1) if vals else None
        memory[f"{prefix}_max_mb"] = round(max(vals), 1) if vals else None

    return {
        "n": n,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "exact_match": round(exact_matches / n, 4),
        "field_accuracy_mean": round(field_accuracy_mean, 4),
        "json_valid_rate": round(json_valid_count / n, 4),
        "schema_valid_rate": round(schema_valid_count / n, 4),
        "error_rate": round(errors / n, 4),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "exact_matches": exact_matches},
        "latency_ms": {
            "mean": round(total_latency / n, 2),
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "max": round(max(latencies), 2),
            "total": round(total_latency, 2),
        },
        "tokens": {
            "output_mean": round(sum(output_tokens) / n, 2),
            "output_total": int(sum(output_tokens)),
            "prompt_mean": round(sum(prompt_tokens) / n, 2),
            "tokens_per_second_mean": round(sum(tps_values) / len(tps_values), 2) if tps_values else 0.0,
        },
        "memory": memory,
        "fields": fields_report,
    }


def flatten_metrics(result: dict[str, Any]) -> dict[str, float]:
    """Превращает вложенный результат в плоский словарь чисел для MLflow/CSV."""
    flat: dict[str, float] = {
        "micro_f1": result["micro_f1"],
        "micro_precision": result["micro_precision"],
        "micro_recall": result["micro_recall"],
        "macro_f1": result["macro_f1"],
        "exact_match": result["exact_match"],
        "field_accuracy_mean": result["field_accuracy_mean"],
        "json_valid_rate": result["json_valid_rate"],
        "schema_valid_rate": result["schema_valid_rate"],
        "error_rate": result["error_rate"],
        "latency_mean_ms": result["latency_ms"]["mean"],
        "latency_p50_ms": result["latency_ms"]["p50"],
        "latency_p95_ms": result["latency_ms"]["p95"],
        "latency_max_ms": result["latency_ms"]["max"],
        "output_tokens_mean": result["tokens"]["output_mean"],
        "output_tokens_total": float(result["tokens"]["output_total"]),
        "prompt_tokens_mean": result["tokens"]["prompt_mean"],
        "tokens_per_second_mean": result["tokens"]["tokens_per_second_mean"],
    }
    for field, stats in result["fields"].items():
        flat[f"field_{field}_f1"] = stats["f1"]
        flat[f"field_{field}_accuracy"] = stats["accuracy"]
        flat[f"field_{field}_precision"] = stats["precision"]
        flat[f"field_{field}_recall"] = stats["recall"]
    mem = result.get("memory", {})
    for key, value in mem.items():
        if value is not None:
            flat[f"memory_{key}"] = float(value)
    return flat


def summarize_errors(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Возвращает компактный список примеров, где ответ не совпал с эталоном."""
    problems: list[dict[str, Any]] = []
    for row in rows:
        label = row["label"]
        pred = row.get("prediction") or {}
        diffs = {
            field: {"gold": label.get(field), "pred": pred.get(field) if field in pred else "<missing>"}
            for field in FIELDS
            if not _value_equal(pred[field] if field in pred else _MISSING, label.get(field))
        }
        if diffs or row.get("error"):
            problems.append(
                {
                    "id": row.get("id"),
                    "error": row.get("error"),
                    "json_valid": row.get("json_valid"),
                    "diffs": diffs,
                }
            )
    return problems
