"""Проверка поднятых сервисов «Тикет-Разбор» по HTTP (локальный smoke-тест)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
BASE = "http://127.0.0.1:8000"
UI = "http://127.0.0.1:8080"
MON = "http://127.0.0.1:8001"
LLM = "http://127.0.0.1:8081"

SAMPLES = {
    "sarcasm": (
        "Замечательная служба доставки! Заказ 903417 с планшетом ждала 14 дней, "
        "курьер даже не позвонил, коробка помята. Спасибо вам огромное!"
    ),
    "double": (
        "С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста."
    ),
    "long": (
        "Добрый день! 3 декабря оформила заказ № 840127 на умные часы. Доставку обещали 6 декабря, "
        "но курьер привёз посылку только 9-го, да ещё и не в тот пункт выдачи. Внутри коробки не "
        "оказалось зарядного кабеля, а сами часы не подключаются к телефону и разряжаются за два "
        "часа. Я очень раздражена: хочу вернуть деньги за этот брак, а не менять товар. Прошу "
        "решить вопрос быстро."
    ),
    "negation": (
        "Не хочу никакого возврата денег, я просто хочу обменять этот телевизор на модель "
        "побольше. Заказ № 508909. Надеюсь, вы не откажете."
    ),
}


def get_json(client: httpx.Client, url: str) -> Any:
    r = client.get(url, timeout=10.0)
    return {"status_code": r.status_code, "body": r.json() if "json" in r.headers.get("content-type", "") else r.text[:300]}


def main() -> int:
    started = time.time()
    with httpx.Client(timeout=httpx.Timeout(150.0, connect=5.0)) as client:
        llm_health = get_json(client, LLM + "/health")
        print("llama /health:", llm_health["status_code"], llm_health["body"])
        adapters = get_json(client, LLM + "/lora-adapters")
        print("llama /lora-adapters:", adapters["status_code"], adapters["body"])
        health = get_json(client, BASE + "/health")
        print("inference /health:", health["status_code"], health["body"])
        cfg = get_json(client, BASE + "/config")
        print("inference /config keys:", cfg["status_code"], list(cfg["body"].keys()) if isinstance(cfg["body"], dict) else cfg["body"])
        print("monitor /health:", get_json(client, MON + "/health"))
        print("ui /api/health:", get_json(client, UI + "/api/health"))
        print("ui /api/config:", get_json(client, UI + "/api/config")["status_code"])
        print("monitor /metrics/summary:", get_json(client, MON + "/metrics/summary")["body"].get("total_requests"))
        prom = client.get(MON + "/metrics", timeout=10.0)
        print("monitor /metrics:", prom.status_code, prom.text.splitlines()[:2])

        results: dict[str, Any] = {}
        plan = [
            ("sarcasm", "finetuned", "zero"),
            ("sarcasm", "base", "zero"),
            ("sarcasm", "finetuned", "few"),
            ("sarcasm", "base", "few"),
            ("double", "finetuned", "zero"),
            ("double", "base", "zero"),
            ("double", "finetuned", "few"),
            ("double", "base", "few"),
            ("long", "finetuned", "zero"),
            ("long", "finetuned", "few"),
            ("negation", "finetuned", "zero"),
            ("negation", "base", "zero"),
        ]
        for key, variant, mode in plan:
            t0 = time.perf_counter()
            r = client.post(
                BASE + "/extract",
                json={"text": SAMPLES[key], "model_variant": variant, "prompt_mode": mode, "source": "smoke"},
            )
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            if r.status_code == 200:
                d = r.json()
                results[f"{key}/{variant}/{mode}"] = d
                print(
                    f"[extract] {key:<8} {variant:<9} {mode:<4} {elapsed:>6.0f}мс http={d.get('latency_ms', 0):.0f} "
                    f"adapter={d.get('adapter_applied')} json={d.get('json_valid')} schema={d.get('schema_valid')} "
                    f"tok={d.get('prompt_tokens')}/{d.get('output_tokens')} answer={json.dumps(d.get('answer'), ensure_ascii=False)} "
                    f"raw={str(d.get('raw_output'))[:70]!r}",
                    flush=True,
                )
            else:
                print(f"[extract] {key} {variant} {mode} HTTP {r.status_code}: {r.text[:300]}", flush=True)

        # Проверка валидации UI-прокси и ошибки пустого ввода.
        r = client.post(UI + "/api/extract", json={"text": "", "model_variant": "finetuned", "prompt_mode": "zero"})
        print("ui invalid input:", r.status_code, r.text[:160])
        hist = get_json(client, BASE + "/requests?limit=3")
        body = hist["body"] if isinstance(hist["body"], dict) else {}
        items = body.get("items") or body.get("requests") or []
        print("history items:", len(items), "keys:", list(body.keys()))
        summ = get_json(client, MON + "/metrics/summary")
        sb = summ["body"]
        print("summary total:", sb.get("total_requests"), "by_config keys:", list((sb.get("by_config") or {}).keys())[:10])
        ui_hist = get_json(client, UI + "/api/history?limit=3")
        print("ui history status:", ui_hist["status_code"])

    out = ROOT / "data" / "runtime" / "check_services.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time() - started:.1f}s, saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
