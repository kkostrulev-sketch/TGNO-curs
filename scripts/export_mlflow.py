"""Экспорт запусков MLflow в CSV и JSON (для отчёта и проверки).

Читает tracking-store (по умолчанию SQLite ``mlflow/mlflow.db``) через
``MlflowClient`` и сохраняет:

* ``mlflow/experiments.csv`` — плоская таблица: запуск, теги, параметры, метрики;
* ``mlflow/experiments.json`` — те же данные с вложенными params/metrics/tags.

Запуск MLflow-сервера для экспорта не требуется (чтение напрямую из SQLite
после завершения логирующих процессов).

Пример:
    python scripts/export_mlflow.py
    python scripts/export_mlflow.py --experiment-name support-extraction
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def resolve_path(value: str) -> Path:
    """Преобразует относительный путь в абсолютный от корня проекта."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_tracking_uri(raw: str) -> str:
    """Превращает путь к файлу/SQLite в корректный tracking URI."""
    if "://" in raw:
        return raw
    path = resolve_path(raw)
    if path.suffix in {".db", ".sqlite", ".sqlite3"} or not path.exists():
        return "sqlite:///" + str(path.resolve()).replace("\\", "/")
    return "file:///" + str(path.resolve()).replace("\\", "/")


def ms_to_iso(value: Any) -> str | None:
    """Переводит миллисекунды epoch в ISO-8601 UTC (``Z``)."""
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(number / 1000.0, tz=timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI экспорта."""
    parser = argparse.ArgumentParser(description="Экспорт запусков MLflow в CSV/JSON")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db"),
        help="Tracking URI MLflow (SQLite-файл, каталог mlruns или http://...)",
    )
    parser.add_argument(
        "--experiment-name",
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", "support-extraction"),
        help="Имя эксперимента (пусто — все эксперименты)",
    )
    parser.add_argument("--output-dir", default="mlflow")
    return parser.parse_args(argv)


def collect_runs(tracking_uri: str, experiment_name: str | None) -> list[dict[str, Any]]:
    """Возвращает список запусков MLflow с тегами, параметрами и метриками."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    if experiment_name:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise RuntimeError(f"Эксперимент MLflow не найден: {experiment_name!r}")
        experiments = [experiment]
    else:
        experiments = [
            exp
            for exp in client.search_experiments()
            if exp.name not in {"Default"} and not exp.name.startswith("smoke")
        ]

    runs_out: list[dict[str, Any]] = []
    for exp in experiments:
        runs = client.search_runs(
            [exp.experiment_id],
            order_by=["attributes.start_time ASC"],
            max_results=500,
        )
        for run in runs:
            start_ms = run.info.start_time
            end_ms = run.info.end_time
            run_window = (
                round((float(end_ms) - float(start_ms)) / 1000.0, 1)
                if start_ms is not None and end_ms is not None
                else None
            )
            tags = {k: v for k, v in (run.data.tags or {}).items() if not k.startswith("mlflow.")}
            run_name = (run.data.tags or {}).get("mlflow.runName") or run.info.run_name or run.info.run_id[:8]
            params = {k: v for k, v in (run.data.params or {}).items()}
            metrics = {k: float(v) for k, v in (run.data.metrics or {}).items()}
            # Фактическое время вычислений: у обучения это train_runtime_sec,
            # у оценки — duration_sec. Окно run (end_time - start_time) оставляем
            # отдельным полем run_window_sec как есть.
            if "train_runtime_sec" in metrics:
                duration = round(metrics["train_runtime_sec"], 1)
            elif "duration_sec" in metrics:
                duration = round(metrics["duration_sec"], 1)
            else:
                duration = run_window
            runs_out.append(
                {
                    "experiment": exp.name,
                    "run_id": run.info.run_id,
                    "run_name": run_name,
                    "status": run.info.status,
                    "stage": tags.get("stage", ""),
                    "config": tags.get("config") or params.get("config", ""),
                    "model_variant": tags.get("model_variant") or params.get("model_variant", ""),
                    "prompt_mode": tags.get("prompt_mode") or params.get("prompt_mode", ""),
                    "start_time": ms_to_iso(start_ms),
                    "duration_sec": duration,
                    "run_window_sec": run_window,
                    "artifact_uri": run.info.artifact_uri,
                    "tags": tags,
                    "params": params,
                    "metrics": metrics,
                }
            )
    return runs_out


def write_exports(runs: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    """Сохраняет experiments.csv и experiments.json; возвращает пути."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiments.json"
    csv_path = output_dir / "experiments.csv"
    json_path.write_text(
        json.dumps(
            {
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "n_runs": len(runs),
                "runs": runs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    param_keys: list[str] = []
    metric_keys: list[str] = []
    tag_keys: list[str] = []
    for run in runs:
        for key in run["params"]:
            if key not in param_keys:
                param_keys.append(key)
        for key in run["metrics"]:
            if key not in metric_keys:
                metric_keys.append(key)
        for key in run["tags"]:
            if key not in tag_keys:
                tag_keys.append(key)

    base_columns = [
        "experiment",
        "run_name",
        "run_id",
        "status",
        "stage",
        "config",
        "model_variant",
        "prompt_mode",
        "start_time",
        "duration_sec",
        "run_window_sec",
    ]
    fieldnames = (
        base_columns
        + [f"param_{k}" for k in param_keys]
        + [f"metric_{k}" for k in metric_keys]
        + [f"tag_{k}" for k in tag_keys]
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            row: dict[str, Any] = {column: run.get(column, "") for column in base_columns}
            for key in param_keys:
                row[f"param_{key}"] = run["params"].get(key, "")
            for key in metric_keys:
                value = run["metrics"].get(key, "")
                row[f"metric_{key}"] = round(value, 6) if isinstance(value, float) else value
            for key in tag_keys:
                row[f"tag_{key}"] = run["tags"].get(key, "")
            writer.writerow(row)
    return csv_path, json_path


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    args = parse_args(argv)
    uri = normalize_tracking_uri(args.tracking_uri)
    experiment_name = args.experiment_name.strip() or None
    try:
        runs = collect_runs(uri, experiment_name)
    except Exception as exc:
        print(f"[error] Не удалось прочитать MLflow ({uri}): {exc}", file=sys.stderr)
        return 1
    output_dir = resolve_path(args.output_dir)
    csv_path, json_path = write_exports(runs, output_dir)
    print(f"[mlflow] runs={len(runs)} experiment={experiment_name or '*'}")
    for run in runs:
        metrics = run["metrics"]
        interesting = {
            key: round(value, 4)
            for key, value in metrics.items()
            if key in {"micro_f1", "macro_f1", "exact_match", "final_eval_loss", "final_train_loss"}
        }
        print(f"  - {run['run_name']:<18} {run['run_id'][:8]} status={run['status']:<8} {interesting}")
    print(f"[mlflow] CSV:  {csv_path}")
    print(f"[mlflow] JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
