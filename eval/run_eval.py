"""Оценка четырёх конфигураций на тестовом наборе через HTTP API инференса.

Конфигурации:
* ``base_zero`` — базовая Qwen3-0.6B-Base, zero-shot;
* ``base_few``  — базовая, few-shot (4 фиксированных примера);
* ``lora_zero`` — дообученная (LoRA), zero-shot;
* ``lora_few``  — дообученная, few-shot.

Для каждой конфигурации считаются field-level micro/macro F1, exact match,
точность по полям, валидность JSON/схемы, задержки (mean/p50/p95), токены и
RSS процессов llama-server/инференса. Результаты сохраняются в
``eval/results/`` и логируются в MLflow (эксперимент ``support-extraction``).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import httpx  # noqa: E402

from eval.metrics import (  # noqa: E402
    FIELDS,
    evaluate_predictions,
    flatten_metrics,
    summarize_errors,
)

CONFIG_SPECS: dict[str, tuple[str, str]] = {
    "base_zero": ("base", "zero"),
    "base_few": ("base", "few"),
    "lora_zero": ("finetuned", "zero"),
    "lora_few": ("finetuned", "few"),
}
DEFAULT_CONFIGS = "base_zero,base_few,lora_zero,lora_few"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает аргументы командной строки оценки."""
    parser = argparse.ArgumentParser(description="Оценка конфигураций «Тикет-Разбор» через HTTP")
    parser.add_argument("--inference-url", default=os.getenv("INFERENCE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--test-path", default="eval/test.jsonl")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS, help="Список конфигураций через запятую")
    parser.add_argument("--output-dir", default="eval/results")
    parser.add_argument("--timeout", type=float, default=150.0, help="Таймаут одного HTTP-запроса, с")
    parser.add_argument("--sleep", type=float, default=0.0, help="Пауза между запросами, с")
    parser.add_argument("--mlflow-tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db"))
    parser.add_argument("--experiment-name", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "support-extraction"))
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args(argv)


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Читает JSONL-файл построчно."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _psutil_module():
    try:
        import psutil

        return psutil
    except Exception:  # pragma: no cover - psutil опционален
        return None


def _labeled(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Добавляет ключ ``label`` к записям, где эталон сохранён под ``gold``.

    ``eval.metrics`` ожидает ключ ``label`` (как в ``eval/test.jsonl``), а в
    файлах предсказаний эталон хранится под ``gold`` ради совместимости с
    ноутбуком и отчётом. Функция не изменяет исходные записи.
    """
    return [{**row, "label": row["gold"]} for row in records]


def sample_memory_mb() -> dict[str, float | None]:
    """Возвращает RSS (МБ) процессов llama-server и сервиса инференса.

    Используется psutil: на Windows процессы видны как ``llama-server.exe`` и
    ``python.exe -m uvicorn inference.app.main:app``; в Linux-контейнерах —
    аналогично внутри namespace. Если процесс не найден, значение ``None``.
    """
    psutil = _psutil_module()
    result: dict[str, float | None] = {"llama_server_rss_mb": None, "inference_rss_mb": None}
    if psutil is None:
        return result

    llama_total = 0.0
    inference_total = 0.0
    found_llama = False
    found_inference = False
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            info = proc.info
            name = (info.get("name") or "").lower()
            cmdline = " ".join(info.get("cmdline") or []).lower()
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            continue
        if "llama-server" in name or "llama_server" in name or "llama-server" in cmdline:
            llama_total += rss_mb
            found_llama = True
        elif ("inference.app.main" in cmdline or "inference.app.main" in name) and "run_eval" not in cmdline:
            inference_total += rss_mb
            found_inference = True
    if found_llama:
        result["llama_server_rss_mb"] = round(llama_total, 1)
    if found_inference:
        result["inference_rss_mb"] = round(inference_total, 1)
    return result


def run_config(
    client: httpx.Client,
    config_name: str,
    test_rows: list[dict[str, Any]],
    *,
    sleep_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Прогоняет одну конфигурацию по всем тестовым примерам."""
    model_variant, prompt_mode = CONFIG_SPECS[config_name]
    records: list[dict[str, Any]] = []
    memory = sample_memory_mb()
    total = len(test_rows)

    for idx, row in enumerate(test_rows, start=1):
        if idx % 5 == 0:
            memory = sample_memory_mb()
        payload = {
            "text": row["text"],
            "model_variant": model_variant,
            "prompt_mode": prompt_mode,
            "source": "eval",
        }
        started = time.perf_counter()
        error: str | None = None
        data: dict[str, Any] = {}
        try:
            response = client.post("/extract", json=payload)
            elapsed = (time.perf_counter() - started) * 1000.0
            if response.status_code == 200:
                data = response.json()
            else:
                try:
                    detail = response.json().get("detail")
                except ValueError:
                    detail = response.text[:300]
                error = f"HTTP {response.status_code}: {detail}"
        except Exception as exc:  # сеть/таймаут — фиксируем как ошибку запроса
            elapsed = (time.perf_counter() - started) * 1000.0
            error = f"{type(exc).__name__}: {exc}"

        record: dict[str, Any] = {
            "id": row.get("id"),
            "text": row["text"],
            "gold": row["label"],
            "difficulty": row.get("difficulty"),
            "note": row.get("note"),
            "prediction": data.get("answer") if data else None,
            "json_valid": bool(data.get("json_valid", False)),
            "schema_valid": bool(data.get("schema_valid", False)),
            "parse_error": data.get("parse_error"),
            "raw_output": data.get("raw_output"),
            "model": data.get("model"),
            "model_variant": model_variant,
            "prompt_mode": prompt_mode,
            "request_id": data.get("request_id"),
            "latency_ms": float(data.get("latency_ms", elapsed)) if data else round(elapsed, 2),
            "generation_ms": data.get("generation_ms"),
            "prompt_tokens": int(data.get("prompt_tokens", 0)),
            "output_tokens": int(data.get("output_tokens", 0)),
            "finish_reason": data.get("finish_reason"),
            "error": error,
            "llama_server_rss_mb": memory.get("llama_server_rss_mb"),
            "inference_rss_mb": memory.get("inference_rss_mb"),
        }
        records.append(record)
        pred_short = json.dumps(record["prediction"], ensure_ascii=False) if record["prediction"] else "—"
        status = "ok" if error is None else "ERR"
        print(
            f"[{config_name}] {idx:02d}/{total} {record['id']} {status} "
            f"{record['latency_ms']:.0f} мс | {pred_short[:110]}",
            flush=True,
        )
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    metrics = evaluate_predictions(_labeled(records))
    return records, metrics


def write_predictions_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Сохраняет предсказания конфигурации в JSONL."""
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_results_csv(results: list[dict[str, Any]], path: Path) -> None:
    """Сохраняет сводную таблицу метрик конфигураций в CSV."""
    rows: list[dict[str, Any]] = []
    for item in results:
        flat = flatten_metrics(item["metrics"])
        rows.append(
            {
                "config": item["config"],
                "model_variant": item["model_variant"],
                "prompt_mode": item["prompt_mode"],
                "model": item.get("model", ""),
                "n": item["metrics"]["n"],
                **flat,
            }
        )
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_chart(results: list[dict[str, Any]], path: Path) -> None:
    """Рисует сравнительный график качества и задержек по конфигурациям."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        return
    names = [item["config"] for item in results]
    micro = [item["metrics"]["micro_f1"] for item in results]
    macro = [item["metrics"]["macro_f1"] for item in results]
    exact = [item["metrics"]["exact_match"] for item in results]
    lat_mean = [item["metrics"]["latency_ms"]["mean"] / 1000.0 for item in results]
    lat_p95 = [item["metrics"]["latency_ms"]["p95"] / 1000.0 for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)
    x = range(len(names))
    width = 0.26
    axes[0].bar([i - width for i in x], micro, width, label="micro-F1", color="#4f46e5")
    axes[0].bar(list(x), macro, width, label="macro-F1", color="#0ea5e9")
    axes[0].bar([i + width for i in x], exact, width, label="exact match", color="#10b981")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Доля")
    axes[0].set_title("Качество извлечения полей (50 примеров)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].bar([i - 0.18 for i in x], lat_mean, 0.36, label="среднее", color="#f59e0b")
    axes[1].bar([i + 0.18 for i in x], lat_p95, 0.36, label="p95", color="#ef4444")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Время ответа, с")
    axes[1].set_title("Задержка инференса (CPU)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _prepare_mlflow(args: argparse.Namespace) -> Any | None:
    """Настраивает MLflow (tracking URI и эксперимент).

    Возвращает модуль ``mlflow`` или ``None``, если логирование отключено
    (``--no-mlflow``) или MLflow недоступен: оценка не должна падать из-за него.
    """
    if args.no_mlflow:
        return None
    try:
        import mlflow
    except Exception as exc:  # pragma: no cover
        print(f"[warn] MLflow недоступен: {exc}", file=sys.stderr)
        return None
    try:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
        mlflow.set_experiment(args.experiment_name)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] Не удалось настроить MLflow: {exc}", file=sys.stderr)
        return None
    return mlflow


def _log_eval_run(
    mlflow: Any,
    args: argparse.Namespace,
    item: dict[str, Any],
    pred_path: Path | None,
) -> None:
    """Логирует параметры, метрики и артефакты одного прогона в открытый run.

    Run открывается в ``main`` до старта ``run_config``, поэтому окно run
    в MLflow совпадает с реальным временем прогона конфигурации; фактическая
    длительность дополнительно сохраняется метрикой ``duration_sec``.
    """
    config_name = item["config"]
    mlflow.set_tags(
        {
            "stage": "eval",
            "config": config_name,
            "model_variant": item["model_variant"],
            "prompt_mode": item["prompt_mode"],
            "test_set": "eval/test.jsonl",
        }
    )
    params: dict[str, Any] = {
        "config": config_name,
        "model_variant": item["model_variant"],
        "prompt_mode": item["prompt_mode"],
        "model": item.get("model") or "",
        "n_examples": item["metrics"]["n"],
        "inference_url": args.inference_url,
        "decoding": "greedy (temperature=0, top_k=1)",
        "prompt_prefix": '{"category":',
    }
    if item.get("prompt_tokens_mean") is not None:
        params["prompt_tokens_mean"] = item["prompt_tokens_mean"]
    for key, value in params.items():
        if value is not None and value != "":
            mlflow.log_param(key, value)
    flat = flatten_metrics(item["metrics"])
    flat["duration_sec"] = float(item.get("duration_sec") or 0.0)
    mlflow.log_metrics(flat)
    if pred_path and pred_path.exists():
        mlflow.log_artifact(str(pred_path), artifact_path="predictions")
        errors = summarize_errors(_labeled(load_jsonl(pred_path)))
        err_path = pred_path.with_name(f"errors_{config_name}.json")
        err_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(err_path), artifact_path="predictions")


def log_eval_summary_to_mlflow(
    mlflow: Any,
    results: list[dict[str, Any]],
    summary_files: dict[str, Path],
) -> str | None:
    """Логирует сводный run ``eval_summary``; его длительность — сумма времени прогонов."""
    try:
        with mlflow.start_run(run_name="eval_summary") as run:
            mlflow.set_tags({"stage": "eval_summary", "test_set": "eval/test.jsonl"})
            mlflow.log_param("n_configs", len(results))
            best = max(results, key=lambda it: it["metrics"]["micro_f1"])
            mlflow.log_metric("best_micro_f1", best["metrics"]["micro_f1"])
            mlflow.log_metric(
                "duration_sec",
                round(sum(float(item.get("duration_sec") or 0.0) for item in results), 2),
            )
            for item in results:
                mlflow.log_metric(f"micro_f1_{item['config']}", item["metrics"]["micro_f1"])
                mlflow.log_metric(f"latency_mean_ms_{item['config']}", item["metrics"]["latency_ms"]["mean"])
            for path in summary_files.values():
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path="summary")
            run_id = run.info.run_id
            print(f"[mlflow] run eval_summary: {run_id}", flush=True)
            return run_id
    except Exception as exc:  # pragma: no cover - оценка важнее логирования
        print(f"[warn] Не удалось залогировать eval_summary в MLflow: {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    """Точка входа: прогон конфигураций, метрики, файлы результатов, MLflow."""
    args = parse_args(argv)
    test_rows = load_jsonl(_resolve(args.test_path))
    config_names = [name.strip() for name in args.configs.split(",") if name.strip()]
    unknown = [name for name in config_names if name not in CONFIG_SPECS]
    if unknown:
        print(f"Неизвестные конфигурации: {unknown}. Доступны: {list(CONFIG_SPECS)}", file=sys.stderr)
        return 2

    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = args.inference_url.rstrip("/")

    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(args.timeout, connect=5.0)) as client:
        try:
            health = client.get("/health", timeout=10.0).json()
        except Exception as exc:
            print(f"Сервис инференса недоступен по {base_url}: {exc}", file=sys.stderr)
            return 3
        print(
            f"[eval] inference={base_url} status={health.get('status')} "
            f"llm_ready={health.get('llm_ready')} adapter_loaded={health.get('adapter_loaded')}",
            flush=True,
        )
        if not health.get("llm_ready"):
            print("llama.cpp недоступен — оценка невозможна", file=sys.stderr)
            return 4
        if any(name.startswith("lora") for name in config_names) and not health.get("adapter_loaded"):
            print(
                "[warn] LoRA-адаптер не загружен в llama-server: lora-конфигурации вернут 503 и получат F1=0",
                file=sys.stderr,
            )

        mlflow = _prepare_mlflow(args)
        run_ids: list[str] = []
        results: list[dict[str, Any]] = []
        predictions_files: dict[str, Path] = {}
        for config_name in config_names:
            model_variant, prompt_mode = CONFIG_SPECS[config_name]
            print(f"\n=== Конфигурация {config_name} ({model_variant}/{prompt_mode}) ===", flush=True)
            # Run открывается до старта прогона, чтобы его длительность в MLflow
            # совпадала с реальным временем оценки конфигурации.
            active_run_id: str | None = None
            if mlflow is not None:
                try:
                    active_run_id = mlflow.start_run(run_name=f"eval_{config_name}").info.run_id
                except Exception as exc:  # pragma: no cover
                    print(f"[warn] MLflow start_run eval_{config_name}: {exc}", file=sys.stderr)
                    active_run_id = None
            try:
                started = time.perf_counter()
                records, metrics = run_config(client, config_name, test_rows, sleep_seconds=args.sleep)
                duration = time.perf_counter() - started
                pred_path = output_dir / f"predictions_{config_name}.jsonl"
                write_predictions_jsonl(records, pred_path)
                predictions_files[config_name] = pred_path
                key = next((r for r in records if r.get("model")), {})
                item = {
                    "config": config_name,
                    "model_variant": model_variant,
                    "prompt_mode": prompt_mode,
                    "model": key.get("model") or ("finetuned" if model_variant == "finetuned" else "base"),
                    "duration_sec": round(duration, 2),
                    "prompt_tokens_mean": metrics["tokens"]["prompt_mean"],
                    "metrics": metrics,
                }
                results.append(item)
                print(
                    f"[{config_name}] micro_f1={metrics['micro_f1']:.4f} macro_f1={metrics['macro_f1']:.4f} "
                    f"exact={metrics['exact_match']:.4f} json_valid={metrics['json_valid_rate']:.4f} "
                    f"latency_mean={metrics['latency_ms']['mean']:.0f}ms p95={metrics['latency_ms']['p95']:.0f}ms "
                    f"duration={duration:.0f}s",
                    flush=True,
                )
                if mlflow is not None and active_run_id is not None:
                    try:
                        _log_eval_run(mlflow, args, item, pred_path)
                        run_ids.append(active_run_id)
                        print(f"[mlflow] run eval_{config_name}: {active_run_id}", flush=True)
                    except Exception as exc:  # pragma: no cover - оценка важнее логирования
                        print(f"[warn] Не удалось залогировать eval_{config_name}: {exc}", file=sys.stderr)
            except Exception:
                if mlflow is not None and active_run_id is not None:
                    try:
                        mlflow.end_run(status="FAILED")
                    except Exception:  # pragma: no cover
                        pass
                raise
            else:
                if mlflow is not None and active_run_id is not None:
                    try:
                        mlflow.end_run()
                    except Exception as exc:  # pragma: no cover
                        print(f"[warn] MLflow end_run eval_{config_name}: {exc}", file=sys.stderr)

    # Сводные файлы
    results_json_path = output_dir / "eval_results.json"
    results_csv_path = output_dir / "eval_results.csv"
    chart_path = output_dir / "eval_chart.png"
    results_json_path.write_text(
        json.dumps(
            {
                "test_path": args.test_path,
                "n_examples": len(test_rows),
                "inference_url": base_url,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "configs": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_results_csv(results, results_csv_path)
    make_chart(results, chart_path)
    summary_files = {"results_json": results_json_path, "results_csv": results_csv_path, "chart": chart_path}
    if mlflow is not None:
        summary_run_id = log_eval_summary_to_mlflow(mlflow, results, summary_files)
        if summary_run_id:
            run_ids.append(summary_run_id)

    print("\n=== Итоговая таблица ===")
    header = f"{'config':<10} {'microF1':>8} {'macroF1':>8} {'exact':>7} {'fieldAcc':>9} {'JSON':>6} {'лат.ср':>8} {'p95':>8} {'ток/с':>6} {'LLM RSS':>9}"
    print(header)
    for item in results:
        m = item["metrics"]
        rss = m["memory"].get("llama_server_mean_mb")
        print(
            f"{item['config']:<10} {m['micro_f1']:>8.4f} {m['macro_f1']:>8.4f} {m['exact_match']:>7.4f} "
            f"{m['field_accuracy_mean']:>9.4f} {m['json_valid_rate']:>6.2f} {m['latency_ms']['mean']:>8.0f} "
            f"{m['latency_ms']['p95']:>8.0f} {m['tokens']['tokens_per_second_mean']:>6.1f} "
            f"{(f'{rss:.0f} МБ' if rss else '—'):>9}"
        )
    print(f"\nФайлы: {results_json_path}, {results_csv_path}, {chart_path}")
    if run_ids:
        print(f"MLflow runs: {', '.join(run_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
