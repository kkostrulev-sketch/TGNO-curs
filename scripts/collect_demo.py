"""Живая демонстрация: реальные запросы к инференсу и сохранение ответов.

Скрипт отправляет в ``POST /extract`` те же «неудобные» обращения, что есть
в UI (мошенничество с телефоном-дистрактором, отрицание возврата, вопрос об
условиях возврата без требования денег, двойное списание), и сохраняет полные
ответы на все 4 конфигурации в JSON для отчёта ``НЕ СКИДЫВАТЬ.docx``.

Запуск:
    python scripts/collect_demo.py --inference-url http://127.0.0.1:8000 \
        --out data/runtime/demo_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLES: dict[str, dict[str, str]] = {
    "fraud": {
        "title": "Мошенничество и телефон-дистрактор",
        "text": (
            "Кто-то привязал свою карту к моему профилю и оплатил с неё заказ на 7 000 рублей. "
            "Я этого не делала! Срочно отмените платёж и верните деньги, буду писать заявление в полицию. "
            "Для связи: +7 912 555-03-17."
        ),
        "expected": (
            "оплата; критический (мошенничество, угроза полицией); негативный; order_id=null "
            "(телефон — дистрактор, а не заказ); product=null; wants_refund=true"
        ),
    },
    "negation": {
        "title": "Отрицание возврата денег + обмен",
        "text": (
            "Не хочу никакого возврата денег, я просто хочу обменять этот телевизор "
            "на модель побольше. Заказ № 508909. Надеюсь, вы не откажете."
        ),
        "expected": (
            "возврат (обмен товара); средний; нейтральный; ORD-508909; телевизор; wants_refund=false"
        ),
    },
    "return_question": {
        "title": "Вопрос об условиях возврата без требования денег",
        "text": (
            "Подскажите, пожалуйста, можно ли вернуть смартфон, купленный неделю назад, "
            "если упаковка вскрыта? И вернут ли деньги полностью?"
        ),
        "expected": (
            "возврат; низкий (вопрос, а не проблема); нейтральный; order_id=null; смартфон; "
            "wants_refund=false (спрашивает об условиях, а не требует вернуть деньги)"
        ),
    },
    "double": {
        "title": "Двойное списание (сравнение 4 конфигураций)",
        "text": (
            "С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста."
        ),
        "expected": (
            "оплата; высокий (двойное списание); негативный; ORD-318704; product=null; wants_refund=true"
        ),
    },
}

CONFIGS: dict[str, tuple[str, str]] = {
    "finetuned_zero": ("finetuned", "zero"),
    "finetuned_few": ("finetuned", "few"),
    "base_zero": ("base", "zero"),
    "base_few": ("base", "few"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI."""
    parser = argparse.ArgumentParser(description="Живая демонстрация запросов к «Тикет-Разбор»")
    parser.add_argument("--inference-url", default=os.getenv("INFERENCE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--out", default="data/runtime/demo_results.json")
    parser.add_argument("--timeout", type=float, default=150.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Выполняет демонстрационные запросы и сохраняет ответы."""
    args = parse_args(argv)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_configs = ["finetuned_zero", "finetuned_few", "base_zero", "base_few"]
    plan: dict[str, list[str]] = {sample_key: list(all_configs) for sample_key in SAMPLES}
    results: dict[str, Any] = {}
    base_url = args.inference_url.rstrip("/")
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(args.timeout, connect=5.0)) as client:
        for sample_key, config_keys in plan.items():
            sample = SAMPLES[sample_key]
            results[sample_key] = {
                "title": sample["title"],
                "text": sample["text"],
                "expected": sample["expected"],
                "runs": {},
            }
            for config_key in config_keys:
                variant, mode = CONFIGS[config_key]
                started = time.perf_counter()
                try:
                    response = client.post(
                        "/extract",
                        json={
                            "text": sample["text"],
                            "model_variant": variant,
                            "prompt_mode": mode,
                            "source": "ui",
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    data["http_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                    results[sample_key]["runs"][config_key] = data
                    print(
                        f"[demo] {sample_key:<8} {config_key:<15} ok {data.get('latency_ms', 0):.0f} мс "
                        f"json={data.get('json_valid')} schema={data.get('schema_valid')} "
                        f"answer={json.dumps(data.get('answer'), ensure_ascii=False)}",
                        flush=True,
                    )
                except Exception as exc:  # ошибку сохраняем, чтобы не терять остальные примеры
                    results[sample_key]["runs"][config_key] = {"error": f"{type(exc).__name__}: {exc}"}
                    print(f"[demo] {sample_key} {config_key} ERROR: {exc}", file=sys.stderr, flush=True)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inference_url": base_url,
        "samples": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[demo] сохранено: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
