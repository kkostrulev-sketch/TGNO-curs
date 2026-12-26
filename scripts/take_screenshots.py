"""Снимки экрана UI, MLflow, Swagger и pytest для отчёта (Playwright + Edge).

Требуется установленный браузер Microsoft Edge и пакет ``playwright``
(``pip install playwright``, браузеры скачивать не нужно — используется
системный Edge: ``channel="msedge"``). Скрипт не входит в runtime-зависимости
сервиса: он нужен только для подготовки скриншотов.

Перед запуском должны быть подняты сервисы (``python scripts/start_all.py``),
выполнены обучение/оценка (чтобы в MLflow были запуски) и хотя бы один
UI-запрос (скрипт сам выполняет демонстрационные запросы).

Запуск:
    python scripts/take_screenshots.py --ui-url http://127.0.0.1:8080 \
        --mlflow-url http://127.0.0.1:5000 --out-dir screenshots
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEMO_FRAUD = (
    "Кто-то привязал свою карту к моему профилю и оплатил с неё заказ на 7 000 рублей. "
    "Я этого не делала! Срочно отмените платёж и верните деньги, буду писать заявление в полицию. "
    "Для связи: +7 912 555-03-17."
)
DEMO_RETURN_QUESTION = (
    "Подскажите, пожалуйста, можно ли вернуть смартфон, купленный неделю назад, "
    "если упаковка вскрыта? И вернут ли деньги полностью?"
)
DEMO_DOUBLE = (
    "С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI."""
    parser = argparse.ArgumentParser(description="Скриншоты «Тикет-Разбор» через Playwright + Edge")
    parser.add_argument("--ui-url", default="http://127.0.0.1:8080")
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5000")
    parser.add_argument("--out-dir", default="screenshots")
    parser.add_argument("--include-mlflow", action="store_true", help="Снимать MLflow UI")
    parser.add_argument("--include-tests", action="store_true", help="Снять вывод pytest")
    parser.add_argument("--timeout-ms", type=int, default=150000)
    return parser.parse_args(argv)


def wait_result(page, timeout_ms: int) -> None:
    """Ждёт, пока в карточке результата появятся поля ответа."""
    page.wait_for_selector("#result-content:not([hidden]) .field", timeout=timeout_ms)
    page.wait_for_load_state("networkidle", timeout=timeout_ms)
    page.wait_for_timeout(600)


def run_ui(page, ui_url: str, out: Path, timeout_ms: int) -> None:
    """Снимает основные экраны UI, выполняя реальные запросы."""
    page.goto(ui_url, wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(1200)
    page.screenshot(path=str(out / "01_ui_start.png"), full_page=True)

    # 1. Дообученная модель, zero-shot, «неудобный» запрос: мошенничество + телефон-дистрактор.
    page.fill("#text-input", DEMO_FRAUD)
    page.check('input[name="model"][value="finetuned"]')
    page.check('input[name="mode"][value="zero"]')
    page.click("#extract-btn")
    wait_result(page, timeout_ms)
    page.screenshot(path=str(out / "02_ui_finetuned_zero_fraud.png"), full_page=True)

    # 2. Та же модель в few-shot на вопросе об условиях возврата (wants_refund=false).
    page.fill("#text-input", DEMO_RETURN_QUESTION)
    page.check('input[name="mode"][value="few"]')
    page.click("#extract-btn")
    page.wait_for_function(
        "() => !document.getElementById('extract-btn').disabled", timeout=timeout_ms
    )
    page.wait_for_timeout(1200)
    wait_result(page, timeout_ms)
    page.screenshot(path=str(out / "03_ui_finetuned_few_return_question.png"), full_page=True)

    # 3. Базовая модель на том же запросе про мошенничество (видно отличие).
    page.fill("#text-input", DEMO_FRAUD)
    page.check('input[name="model"][value="base"]')
    page.check('input[name="mode"][value="zero"]')
    page.click("#extract-btn")
    page.wait_for_function(
        "() => !document.getElementById('extract-btn').disabled", timeout=timeout_ms
    )
    page.wait_for_timeout(1200)
    wait_result(page, timeout_ms)
    page.screenshot(path=str(out / "04_ui_base_zero_fraud.png"), full_page=True)

    # 4. Сравнение 4 конфигураций на одном запросе.
    page.fill("#text-input", DEMO_DOUBLE)
    page.click("#compare-btn")
    page.wait_for_function(
        "() => !document.getElementById('compare-btn').disabled", timeout=timeout_ms
    )
    page.wait_for_timeout(1500)
    page.locator("#compare-card").scroll_into_view_if_needed()
    page.wait_for_timeout(400)
    page.locator("#compare-card").screenshot(path=str(out / "05_ui_compare_4_configs.png"))
    page.screenshot(path=str(out / "05b_ui_compare_full.png"), full_page=True)

    # 5. История и мониторинг в нижней части страницы.
    page.locator(".monitor-card").scroll_into_view_if_needed()
    page.wait_for_timeout(800)
    page.locator(".monitor-card").screenshot(path=str(out / "06_ui_monitoring.png"))
    page.wait_for_timeout(300)

    # 6. Ошибка/невалидный ввод: пустой текст.
    page.fill("#text-input", "")
    page.click("#extract-btn")
    page.wait_for_timeout(500)
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=str(out / "07_ui_validation_error.png"))


def run_mlflow(page, mlflow_url: str, out: Path) -> None:
    """Снимает обзор эксперимента support-extraction и таблицу запусков.

    MLflow UI — SPA с опросом сети, поэтому ``networkidle`` не наступает:
    используем ``domcontentloaded`` и переключаем разделы через
    ``window.location.hash`` с явными паузами и ожиданием данных.
    """
    base = mlflow_url.rstrip("/")
    page.goto(base, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(3500)
    page.screenshot(path=str(out / "08_mlflow_home.png"))
    page.evaluate("window.location.hash = '#/experiments'")
    page.wait_for_timeout(3500)
    page.screenshot(path=str(out / "09_mlflow_experiments.png"))
    page.evaluate(
        "window.location.hash = "
        "'#/experiments/1/runs?searchFilter=&orderByKey=attributes.start_time&orderByAsc=false'"
    )
    page.wait_for_timeout(5000)
    try:
        page.get_by_text("eval_lora_zero").first.wait_for(timeout=15000)
    except Exception:
        pass  # снимок всё равно сохраняем; данные могли не успеть отрисоваться
    page.wait_for_timeout(1000)
    page.screenshot(path=str(out / "10_mlflow_runs.png"), full_page=True)


def run_tests_screenshot(out: Path) -> None:
    """Запускает pytest и сохраняет скриншот-подобный PNG с его выводом."""
    from PIL import Image, ImageDraw, ImageFont

    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-o", "addopts=", "-v", "--no-header", "--tb=short",
            "--color=no",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    lines = (proc.stdout + proc.stderr).splitlines()
    lines = [line for line in lines if line.strip()][-70:]
    font_size = 16
    line_height = 22
    width = 1500
    height = max(300, 60 + line_height * len(lines))
    img = Image.new("RGB", (width, height), "#0f172a")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    y = 24
    for line in lines:
        color = "#86efac" if "PASSED" in line else ("#fca5a5" if "FAILED" in line or "ERROR" in line else "#e2e8f0")
        draw.text((24, y), line[:170], font=font, fill=color)
        y += line_height
    img.save(out / "11_pytest_results.png")
    print(f"[screenshots] pytest exit={proc.returncode}, tail:\n" + "\n".join(lines[-4:]))


def main(argv: list[str] | None = None) -> int:
    """Точка входа."""
    args = parse_args(argv)
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    started = time.time()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="ru-RU")
        ui_page = context.new_page()
        print("[screenshots] UI:", args.ui_url)
        run_ui(ui_page, args.ui_url, out, args.timeout_ms)
        if args.include_mlflow:
            print("[screenshots] MLflow:", args.mlflow_url)
            mlflow_page = context.new_page()
            run_mlflow(mlflow_page, args.mlflow_url, out)
        browser.close()

    if args.include_tests:
        run_tests_screenshot(out)
    print(f"[screenshots] готово за {time.time() - started:.1f} с → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
