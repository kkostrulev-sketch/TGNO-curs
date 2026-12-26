"""Генерация итогового Word-отчёта «НЕ СКИДЫВАТЬ.docx» из реальных артефактов.

Отчёт собирается по фактическим результатам:
* ``artifacts/lora_adapter/train_summary.json`` и ``train_log_history.json``;
* ``artifacts/lora_adapter/training_curve.png``;
* ``eval/results/eval_results.json``, ``predictions_*.jsonl``, ``eval_chart.png``;
* ``mlflow/experiments.json``;
* ``data/runtime/demo_results.json`` (живая демонстрация);
* ``screenshots/*.png``.

Запуск:
    python scripts/build_report.py
    python scripts/build_report.py --output "НЕ СКИДЫВАТЬ.docx"
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from report_data import load_report_data  # noqa: E402
from report_docx import page_break, setup_document  # noqa: E402
from report_part1 import build_architecture, build_cover, build_summary, build_task, build_toc  # noqa: E402
from report_part2 import build_data, build_training  # noqa: E402
from report_part3 import build_demo  # noqa: E402
from report_part4 import build_evaluation  # noqa: E402
from report_part5 import (  # noqa: E402
    build_mlflow_and_monitoring,
    build_parser_section,
    build_repro_and_conclusions,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI."""
    parser = argparse.ArgumentParser(description="Сборка Word-отчёта «НЕ СКИДЫВАТЬ.docx»")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "НЕ СКИДЫВАТЬ.docx"))
    parser.add_argument("--no-desktop", action="store_true", help="Не копировать файл на рабочий стол")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Собирает отчёт и копирует его на рабочий стол."""
    args = parse_args(argv)
    started = time.time()
    data = load_report_data()
    print(
        f"[report] train_summary={'да' if data.train_summary else 'нет'}, "
        f"eval configs={list(data.metrics)}, mlflow runs={len(data.mlflow_runs)}, "
        f"demo={'да' if data.demo else 'нет'}, token rows={len(data.token_lengths)}, tests={data.tests_total}",
        flush=True,
    )

    doc = setup_document()
    doc.core_properties.title = "Тикет-Разбор — курсовой проект"
    doc.core_properties.author = "Константин Кострулев"
    doc.core_properties.subject = "Структурированное извлечение полей из обращений в поддержку на LoRA-модели Qwen3-0.6B-Base"

    build_cover(doc, data)
    build_toc(doc)
    build_summary(doc, data)
    build_task(doc, data)
    build_architecture(doc, data)
    page_break(doc)
    build_data(doc, data)
    build_training(doc, data)
    page_break(doc)
    build_demo(doc, data)
    page_break(doc)
    build_evaluation(doc, data)
    page_break(doc)
    build_mlflow_and_monitoring(doc, data)
    page_break(doc)
    build_parser_section(doc, data)
    page_break(doc)
    build_repro_and_conclusions(doc, data)

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output))
    size_mb = output.stat().st_size / 2**20
    print(f"[report] сохранено: {output} ({size_mb:.2f} МБ) за {time.time() - started:.1f} с")

    if not args.no_desktop:
        desktop = Path.home() / "Desktop"
        if desktop.exists():
            target = desktop / "НЕ СКИДЫВАТЬ.docx"
            shutil.copy2(output, target)
            print(f"[report] копия на рабочем столе: {target} ({target.stat().st_size / 2**20:.2f} МБ)")
        else:
            print(f"[warn] рабочий стол не найден: {desktop}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
