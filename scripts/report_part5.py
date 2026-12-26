"""Разделы отчёта: MLflow/мониторинг, разбор parser.py, воспроизводимость, выводы."""
from __future__ import annotations

from typing import Any

from report_data import ADAPTER_DIR, PROJECT_ROOT, SCREENSHOTS_DIR, ReportData
from report_docx import add_code, add_image, add_quote, add_table, bullets, h, p


def _plural(count: int, one: str, few: str, many: str) -> str:
    """Согласует существительное с числом: 1 тест, 2 теста, 5 тестов."""
    if count % 10 == 1 and count % 100 != 11:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def build_mlflow_and_monitoring(doc: Any, data: ReportData) -> None:
    """Раздел 8. MLflow и мониторинг."""
    h(doc, "8. MLflow и мониторинг", 1)
    h(doc, "8.1. Эксперимент support-extraction", 2)
    p(
        doc,
        "Все запуски логируются в MLflow (SQLite-backend mlflow/mlflow.db, артефакты в mlruns/, который не "
        "коммитится). Эксперимент support-extraction объединяет обучение, оценку и сводку. Экспорт запусков "
        "для проверки без запуска MLflow-сервера: mlflow/experiments.csv и mlflow/experiments.json "
        "(скрипт scripts/export_mlflow.py; читает SQLite напрямую).",
    )
    runs = data.mlflow_runs
    if runs:
        rows = []
        for run in runs:
            params = run.get("params", {})
            metrics = run.get("metrics", {})
            name = run.get("run_name") or run.get("run_id", "")[:8]
            rows.append(
                (
                    name,
                    run.get("stage") or "—",
                    run.get("config") or "—",
                    _fmt(metrics.get("micro_f1")),
                    _fmt(metrics.get("exact_match")),
                    _fmt(metrics.get("final_eval_loss")),
                    _fmt(metrics.get("final_eval_token_accuracy")),
                    _fmt(metrics.get("latency_mean_ms"), 0),
                    _fmt(run.get("duration_sec"), 1),
                    str(run.get("run_id", ""))[:8],
                )
            )
        add_table(
            doc,
            ["run_name", "stage", "config", "micro-F1", "exact", "eval loss", "tok acc", "latency ср., мс", "длит., с", "run_id"],
            rows,
            widths=[2.45, 1.45, 1.6, 1.45, 1.35, 1.4, 1.35, 1.75, 1.3, 1.3],
            font_size=7.5,
            header_size=7.2,
            first_col_bold=True,
            align_right_from=3,
        )
        n_train = sum(1 for r in runs if r.get("stage") == "train")
        n_eval = sum(1 for r in runs if r.get("stage") == "eval")
        n_sum = sum(1 for r in runs if r.get("stage") == "eval_summary")
        p(
            doc,
            f"В экспорте {len(runs)} запусков: train — {n_train}, eval — {n_eval}, eval_summary — {n_sum}. "
            "Артефакты train-запуска: training_curve.png, train_log_history.json; eval-запусков — "
            "predictions_<config>.jsonl и errors_<config>.json; eval_summary — eval_results.json/csv и eval_chart.png.",
            size=9.3,
        )
        p(
            doc,
            "Колонка «длит., с» — фактическое время вычислений (в экспорте это поле duration_sec): у обучения "
            "train_runtime_sec = 2641.5 с, у eval-прогонов — длительность run_config (150.9–224.6 с), у eval_summary — "
            "сумма времени четырёх конфигураций (717.8 с). Окно run в MLflow UI (рис. 12) показывает те же значения: "
            "44.0 min у lora_train, 2.5–3.7 min у eval-прогонов и 12.0 min у eval_summary. Запуски открываются до "
            "начала обучения и оценки (training/train_lora.py, eval/run_eval.py), а duration_sec дополнительно "
            "логируется в метрики.",
            size=9.0,
        )
    else:
        p(doc, "mlflow/experiments.json пока не сформирован (запустите scripts/export_mlflow.py после обучения и оценки).", italic=True)

    p(doc, "Команды работы с MLflow:", bold=True, space_after=2)
    add_code(
        doc,
        "python -m mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000\n"
        "python scripts/export_mlflow.py --experiment-name support-extraction",
    )
    add_image(doc, SCREENSHOTS_DIR / "08_mlflow_home.png", "Рис. 11. MLflow UI: домашняя страница со списком экспериментов", 16.4)
    add_image(doc, SCREENSHOTS_DIR / "10_mlflow_runs.png", "Рис. 12. MLflow UI: запуски эксперимента support-extraction", 16.4)

    h(doc, "8.2. Сервис мониторинга", 2)
    p(
        doc,
        "Мониторинг (monitor/, порт 8001) — отдельный FastAPI-сервис, который читает SQLite-журнал инференса "
        "в режиме только чтения. Эндпоинты: GET /health, GET /metrics/summary?window_minutes=0&include_eval=false "
        "и GET /metrics?include_eval=false (Prometheus 0.0.4). UI обращается к мониторингу через свой прокси "
        "/api/monitor/summary и /api/monitor/prometheus.",
    )
    bullets(
        doc,
        [
            ("Сводка /metrics/summary: ", "total_requests, failed_requests, failure_rate, avg/p50/p95/max латентности, суммарные и средние выходные токены, prompt-токены, tokens_per_second, доли json_valid/schema_valid, разрез by_config (model_variant/prompt_mode) и by_source."),
            ("Окно и eval: ", "window_minutes ограничивает выборку последними минутами; source=eval по умолчанию исключается, чтобы 200 запросов оценки не искажали живую эксплуатационную картину; include_eval=true показывает всё."),
            ("Prometheus: ", "метрики support_requests_total, support_failed_requests_total, support_latency_avg_ms, support_latency_p95_ms, support_json_valid_rate, support_schema_valid_rate, support_output_tokens_total, support_tokens_per_second_avg и др. в текстовом формате Prometheus 0.0.4."),
            ("Живое обновление: ", "после каждого запроса UI перезагружает историю, сводку мониторинга и статусы; ошибки 502/503 записываются в журнал и учитываются в failed_requests."),
        ],
    )
    add_image(doc, SCREENSHOTS_DIR / "06_ui_monitoring.png", "Рис. 13. Панель мониторинга в UI: KPI и разрез по конфигурациям", 16.4)


def build_parser_section(doc: Any, data: ReportData) -> None:
    """Раздел 9. Разбор файла parser.py и небольшое изменение."""
    h(doc, "9. Разбор файла inference/app/parser.py и небольшое изменение", 1)
    p(
        doc,
        "Файл inference/app/parser.py — «ворота» между свободным текстом модели и структурированным ответом "
        "API. Он не зависит от FastAPI, llama.cpp и БД, поэтому легко тестируется (53 теста в tests/test_parser.py) "
        "и одинаково используется сервисом инференса и скриптом оценки.",
    )
    h(doc, "9.1. Что делает файл", 2)
    bullets(
        doc,
        [
            ("extract_json_object(raw_text): ", "снимает возможные ```-обёртки, находит первый сбалансированный объект {…} (учитывая строки и экранирование), вызывает json.loads. При синтаксической ошибке возвращает (None, фрагмент, сообщение) — JSON не «ремонтируется»."),
            ("normalize_order_id: ", "приводит «123456», «ORD-123456», «№ 123456», «заказ 123456» к ORD-123456; null/пустые строки → None; нераспознанное оставляет как есть, чтобы валидация схемы его отклонила."),
            ("normalize_product / normalize_enum: ", "снимает регистр, лишние пробелы/дефисы, ё→е, применяет алиасы (телефон → смартфон, умные часы → умные_часы, техподдержка → техническая_поддержка)."),
            ("normalize_wants_refund: ", "bool, «да/нет», «true/false», 1/0 → bool; остальное остаётся как есть и не проходит схему."),
            ("normalize_record / validate_record: ", "нормализует известные поля, затем проверяет наличие всех 6 ключей и допустимость значений (order_id — ORD-\\d{6} или None, product — из списка или None, wants_refund — строго bool). Лишние ключи не удаляются и приводят к schema_valid=False."),
            ("parse_model_output(raw_text): ", "полный конвейер: извлечение → нормализация → валидация; возвращает датакласс ParseResult(parsed, json_valid, schema_valid, raw_json_text, error, missing_fields, invalid_fields)."),
        ],
    )
    add_code(
        doc,
        'raw = \'{"category":\' + completion.content         # префикс из промпта\n'
        "parsed = parse_model_output(raw)\n"
        "answer = parsed.parsed          # dict или None\n"
        "json_ok = parsed.json_valid      # синтаксис JSON\n"
        "schema_ok = parsed.schema_valid  # все 6 полей и допустимые значения",
        caption="Как инференс вызывает парсер (inference/app/main.py)",
    )
    add_quote(
        doc,
        "Принципиальное решение: парсер не исправляет невалидный синтаксис (запятые, кавычки, пропущенные "
        "скобки). Иначе метрика json_valid_rate перестала бы отражать реальные ошибки модели, а «ремонт» мог бы "
        "молча портить данные. Допускается только нормализация значений-синонимов и выделение JSON из текста.",
        label="Почему так",
    )

    h(doc, "9.2. Небольшое изменение: устойчивое распознавание order_id", 2)
    p(
        doc,
        "Проблема: модель или внешний клиент может вернуть номер заказа в виде «заказ 123456» или «заявка-777888». "
        "Старое регулярное выражение принимало только «123456» и «ORD-123456», поэтому такие значения не "
        "нормализовались и валидация схемы отклоняла корректный по смыслу номер.",
    )
    add_code(
        doc,
        "# было (inference/app/parser.py):\n"
        '_ORDER_RE = re.compile(r"^(?:ord[\\s\\-_]*)?(\\d{6})$", re.IGNORECASE)\n\n'
        "# стало:\n"
        '_ORDER_RE = re.compile(\n'
        '    r"^(?:(?:заказ|заявка|order|ord)[\\s\\-_№#:]*)?(\\d{6})$",\n'
        "    re.IGNORECASE,\n"
        ")",
        caption="Изменение одной регулярной строки",
    )
    p(
        doc,
        "Добавлены русские префиксы «заказ», «заявка» и разделители (пробел, дефис, подчёркивание, №, #, двоеточие). "
        "Логика normalize_order_id не менялась: перед сопоставлением строка уже очищается от крайних знаков "
        "препинания (strip('.,;№#')), поэтому «№ 654321» и «Заказ № 654321» корректно приводятся к ORD-654321.",
    )
    add_code(
        doc,
        "# добавлено в tests/test_parser.py (параметризация test_normalize_order_id):\n"
        '("заказ 123456", "ORD-123456"),\n'
        '("Заказ № 654321", "ORD-654321"),\n'
        '("заявка-777888", "ORD-777888"),\n'
        '("order: 123456", "ORD-123456"),',
        caption="Тесты на новое поведение",
    )
    p(
        doc,
        "Проверка: pytest tests/test_parser.py — 53 passed; полный набор проекта — "
        f"{data.tests_total} passed. Изменение локальное, не затрагивает синтаксический разбор JSON и не влияет "
        "на уже корректные значения ORD-XXXXXX.",
    )

    h(doc, "9.3. Карта файлов проекта (что отвечает за что)", 2)
    file_rows = [
        ("inference/app/prompts.py", "Схема полей, допустимые значения, инструкция, префикс ответа, 4 few-shot примера, сборка zero/few промпта, канонический JSON."),
        ("inference/app/parser.py", "Извлечение JSON из текста, нормализация значений, валидация схемы (разобран выше)."),
        ("inference/app/llm_client.py", "HTTP-клиент llama.cpp: /health, /lora-adapters, /completion; per-request поле lora; таймауты и ошибки."),
        ("inference/app/main.py", "FastAPI инференса: /health, /config, /extract, /requests; сборка промпта, запись в SQLite, коды 502/503."),
        ("storage/repository.py", "SQLite WAL: init_db, insert_request, get_request, list_requests, count_requests, fetch_metric_rows, delete_requests; фильтрация source=eval."),
        ("storage/metrics.py", "percentile (линейная интерполяция) и summarize_requests: агрегаты для мониторинга, разрез by_config/by_source."),
        ("monitor/app/main.py", "Read-only FastAPI мониторинга: /health, /metrics/summary (JSON), /metrics (Prometheus 0.0.4)."),
        ("ui/app/main.py", "FastAPI UI: раздача статики и HTTP-прокси /api/* к инференсу и мониторингу; ошибки upstream → 502/504."),
        ("ui/app/static/app.js", "Клиентская логика: запросы, карточки полей, сравнение 4 конфигураций, история, мониторинг, статусы."),
        ("eval/metrics.py", "Чистые функции метрик: пары поле=значение, micro/macro F1, exact match, per-field, задержки/токены/память, summarize_errors."),
        ("eval/run_eval.py", "Прогон 4 конфигураций через HTTP /extract, сохранение predictions_*.jsonl, eval_results.json/csv, графика, логирование в MLflow."),
        ("training/train_lora.py", "LoRA-обучение Qwen3-0.6B-Base (PEFT+TRL), проверка длин, FP32+checkpointing, сохранение адаптера, сводки и кривой, MLflow."),
        ("scripts/start_all.py", "Оркестратор локального запуска: .env, проверка/скачивание GGUF, llama-server с --lora, 4 сервиса, health-check, Ctrl+C."),
        ("scripts/download_model.py", "Автоскачивание GGUF: HTTP Range-докачка, проверка размера и SHA-256, атомарная запись."),
        ("scripts/export_mlflow.py", "Экспорт запусков MLflow из SQLite в mlflow/experiments.csv и experiments.json."),
        ("docker-compose.yml", "Сервисы model-init (скачивание GGUF в volume), llm, inference, monitor, ui, mlflow; healthcheck и зависимости."),
    ]
    add_table(doc, ["Файл", "Назначение в одном-двух предложениях"], file_rows, widths=[4.6, 12.8], font_size=7.8, first_col_bold=True)


def build_repro_and_conclusions(doc: Any, data: ReportData) -> None:
    """Разделы 10–11: воспроизводимость, ограничения, выводы, Q&A."""
    h(doc, "10. Воспроизводимость, тесты и ограничения", 1)
    h(doc, "10.1. Команды полного цикла", 2)
    add_code(
        doc,
        "# 1. окружение и запуск всех сервисов одной командой (CPU)\n"
        "python -m venv .venv && .venv\\Scripts\\activate\n"
        "pip install -r requirements.txt\n"
        "python scripts/start_all.py\n\n"
        "# 2. оценка 4 конфигураций (в отдельном терминале, сервисы уже запущены)\n"
        "python eval/run_eval.py --inference-url http://127.0.0.1:8000 \\\n"
        "    --mlflow-tracking-uri sqlite:///mlflow/mlflow.db\n\n"
        "# 3. экспорт MLflow, демо-запросы, скриншоты, отчёт\n"
        "python scripts/export_mlflow.py\n"
        "python scripts/collect_demo.py\n"
        "python scripts/take_screenshots.py --include-mlflow --include-tests\n"
        "python scripts/build_report.py\n\n"
        "# 4. тесты и ноутбуки\n"
        "python -m pytest -q\n"
        "python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb \\\n"
        "    --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=python3",
        caption="Полный цикл воспроизведения (Windows PowerShell)",
    )
    p(
        doc,
        "Обучение (отдельно, GPU желательна; команда из раздела 5): training/train_lora.py с --max-length 800, "
        "затем конвертация адаптера convert_lora_to_gguf.py. При первом запуске start_all.py, если файл модели "
        "models/Qwen3-0.6B-Base-Q8_0.gguf отсутствует, scripts/download_model.py скачивает GGUF с Hugging Face "
        "(докачка Range, проверка размера и опционально SHA-256).",
        size=9.4,
    )
    h(doc, "10.2. Тесты и контроль качества", 2)
    p(
        doc,
        f"pytest: {data.tests_total} {_plural(data.tests_total, 'тест', 'теста', 'тестов')}, все проходят. Покрыты: извлечение и нормализация JSON (53 теста парсера), "
        "промпты и порядок ключей, SQLite-репозиторий и метрики, API инференса (с подменой LLM-клиента), "
        "per-request LoRA в клиенте llama.cpp (scale=1.0 для дообученной модели и scale=0.0 для базовой), мониторинг "
        "и Prometheus-формат, UI-прокси через MockTransport (in-process TestClient инференса/мониторинга, включая "
        "502/503/504), метрики оценки (micro/macro F1, null vs пропущенный ключ, bool vs int, summarize_errors) и "
        "скрипт оценки (маппинг эталона gold → label, полный прогон main() через MockTransport). "
        "Скриншот вывода pytest — screenshots/11_pytest_results.png.",
    )
    add_image(doc, SCREENSHOTS_DIR / "11_pytest_results.png", "Рис. 14. Результат запуска pytest (скриншот вывода)", 16.4)
    bullets(
        doc,
        [
            ("Воспроизводимость обучения: ", "seed=42, data_seed=42, жадная генерация, одинаковый модуль промптов для обучения/инференса/оценки, фиксированные few-shot примеры, версии в requirements-*.txt."),
            ("Артефакты оценки: ", "eval/results/predictions_<cfg>.jsonl (все 50 ответов с эталоном), eval_results.json/csv, eval_chart.png, errors_<cfg>.json; ноутбук 03 пересчитывает метрики из предсказаний и сверяет с eval_results.json."),
            ("Ноутбуки: ", "notebooks/01_dataset.ipynb (распределения, пересечения, длины), 02_lora_training.ipynb (конфиг, реальные метрики, кривая, MLflow), 03_evaluation.ipynb (метрики, разрезы, ошибки, MLflow) — все с сохранёнными выводами."),
        ],
    )
    h(doc, "10.3. Ограничения и честные примечания", 2)
    bullets(
        doc,
        [
            ("Docker: ", "Dockerfile'ы (inference, monitor, ui, model-init) и docker-compose.yml (model-init, llm, inference, monitor, ui, mlflow) подготовлены, но в среде подготовки Docker отсутствовал — контейнерная сборка проверена статически, а не запуском. Локальный запуск одной командой проверен реально."),
            ("Сеть и веса: ", "в сети подготовки CDN Hugging Face был недоступен, поэтому локально использовался заранее скачанный GGUF Q8_0; код автоскачивания с Range-докачкой и проверкой размера/SHA-256 реализован в scripts/download_model.py и docker/model-init.Dockerfile. Веса базовой модели в репозиторий не коммитятся."),
            ("GitHub: ", "публикация во внешний GitHub не выполнялась из-за отсутствия токена/авторизации; ведётся локальный git с осмысленной историей коммитов. Команды публикации: git remote add origin <url>; git push -u origin main. .env и веса исключены .gitignore."),
            ("Качество модели: ", "0.6B на CPU — компромисс между скоростью и качеством; тест из 50 примеров даёт ограниченную статистическую точность (1 пример = 0.02 exact match; 1 поле = 1/300 micro-F1), а синтетический train может отличаться от реальных обращений. У дообученной модели zero-shot ошибок по order_id, product и wants_refund нет, а 11 неверных полей в 9 примерах из 50 приходятся на sentiment (5), category (3) и priority (3); они разобраны в разделе 7."),
            ("Инференс: ", "llama-server запускается с --parallel 1, поэтому запросы обрабатываются последовательно; для нагрузки нужен пул слотов/несколько процессов. Лимит 120 с на запрос соблюдается на CPU с запасом (см. таблицу задержек)."),
            ("Безопасность: ", "секреты не коммитятся (.env в .gitignore, есть .env.example); HF_TOKEN читается только из окружения; UI не имеет доступа к БД и не импортирует код инференса/мониторинга."),
        ],
    )

    h(doc, "11. Выводы и ответы на возможные вопросы", 1)
    best_metric = data.metrics.get(data.best, {}) if data.metrics else {}
    conclusions: list[Any] = [
        ("Полный цикл собран и работает: ", "данные → LoRA-обучение → GGUF-адаптер → CPU-инференс llama.cpp → FastAPI/UI → SQLite → мониторинг → MLflow → оценка → ноутбуки/отчёт."),
    ]
    if data.train_summary:
        ts = data.train_summary
        conclusions.append(
            ("Обучение: ", f"одна эпоха ({ts.get('train_steps_total')} шагов) заняла {ts.get('train_runtime_sec', 0) / 60:.1f} мин; "
             f"обучаемых параметров: {ts.get('trainable_params', 0):,} ({100 * ts.get('trainable_params', 0) / max(1, ts.get('total_params', 1)):.3f}% от базовой модели); "
             f"val loss {ts.get('final_eval_loss')}, token accuracy {ts.get('final_eval_token_accuracy')}.")
        )
    if data.metrics:
        bm = data.metrics[data.best]
        conclusions.append(
            ("Оценка: ", f"лучшая конфигурация — {data.best} (micro-F1 {bm['micro_f1']:.4f}, exact match {bm['exact_match']:.4f}, "
             f"среднее время {bm['latency_ms']['mean'] / 1000:.2f} с, p95 {bm['latency_ms']['p95'] / 1000:.2f} с).")
        )
        if "base_zero" in data.metrics and "lora_zero" in data.metrics:
            conclusions.append(
                ("Сравнение с базой: ", f"zero-shot {data.metrics['base_zero']['micro_f1']:.4f} → {data.metrics['lora_zero']['micro_f1']:.4f} "
                 f"({data.metrics['lora_zero']['micro_f1'] - data.metrics['base_zero']['micro_f1']:+.4f}); "
                 f"few-shot {data.metrics['base_few']['micro_f1']:.4f} → {data.metrics['lora_few']['micro_f1']:.4f} "
                 f"({data.metrics['lora_few']['micro_f1'] - data.metrics['base_few']['micro_f1']:+.4f}).")
            )
        conclusions.append(
            ("Метрика и ошибки: ", "micro-F1 по парам поле=значение чувствительна к каждому полю; у дообученной модели "
             "zero-shot F1=1.0 по order_id, product и wants_refund, а 11 ошибок в 9 примерах из 50 сосредоточены "
             "в sentiment (5), category (3) и priority (3) — в основном на границах категорий и hard-примерах "
             "(7 из 11 hard-примеров решены полностью).")
        )
    conclusions.append(
        ("Инженерия: ", f"{data.tests_total} {_plural(data.tests_total, 'модульный тест', 'модульных теста', 'модульных тестов')}, Docker-артефакты, ноутбуки с сохранёнными выводами, Mermaid-схема, скриншоты и воспроизводимые скрипты.")
    )
    bullets(doc, conclusions, numbered=True)

    h(doc, "11.1. Вопросы и краткие ответы для защиты", 2)
    qa = [
        ("Почему micro-F1 по парам «поле=значение», а не обычная accuracy?", "Пара (поле, значение) учитывает каждое из 6 полей, включая null, штрафует за пропуск, лишний ключ, неверное значение и невалидный JSON. Построчная accuracy не показывает, какое именно поле ошиблось, а усреднённая по полям accuracy не различает пропущенный ключ и невалидный JSON; micro-F1 по парам чувствительна к каждому из этих случаев."),
        ("Почему LoRA r=16, alpha=32?", "Низкоранговый адаптер 10,09 млн параметров (1,665% базы) обучается в FP32 на 6 ГБ; alpha=2r — стандартное масштабирование LoRA (scale = alpha/r = 2), dropout 0.05 снижает переобучение на 1600 синтетических примерах."),
        ("Зачем completion_only_loss=True?", "Модель должна не пересказывать инструкцию и обращение, а только дописывать JSON после фиксированного префикса {\"category\":. Маскирование промпта в loss ускоряет обучение и не тратит градиент на ~650 токенов контекста."),
        ("Почему max_length=800?", "Полная длина prompt+completion в train достигает 775 токенов (среднее ~700). При 704 токенах TRL отбрасывает полностью замаскированные примеры и обрезает хвосты ответов; 800 покрывает 100% датасета."),
        ("Как одно и то же llama-server отдаёт базовую и дообученную модель?", "Адаптер загружается при старте (--lora) и по умолчанию применяется ко всем запросам, поэтому в каждом запросе /completion поле lora передаётся явно: для дообученной конфигурации [{\"id\":0,\"scale\":1.0}], для базовой — [{\"id\":0,\"scale\":0.0}]. Состояние не переключается глобально, гонок нет; это подтверждено живой проверкой и тестом tests/test_llm_client.py."),
        ("Почему FP32, а не FP16?", "На связке PyTorch 2.11+cu128 / GTX 1660 Ti FP16-матмул оказался примерно в 7 раз медленнее FP32. FP32 с gradient checkpointing и эффективным батчем 4 помещается в 6 ГБ и обучается за ~44 минуты на эпоху."),
        ("Почему парсер не исправляет невалидный JSON?", "Чтобы метрика json_valid_rate была честной и ошибки модели не маскировались. Парсер лишь извлекает сбалансированный объект и нормализует допустимые варианты значений (номера, товары, булевы строки)."),
        ("Что вернёт сервис, если llama-server недоступен или адаптер не загружен?", "GET /health вернёт status=degraded/llm_ready=false; POST /extract с finetuned без адаптера — 503 и запись в журнал; при ошибке llama.cpp — 502 и запись; UI показывает сообщение, а UI-прокси возвращает 502/504."),
        ("Чем few-shot отличается от LoRA?", "Few-shot добавляет 4 фиксированных примера прямо в промпт, не меняя веса; LoRA меняет веса адаптера и обучается на 1600 примерах в zero-shot формате. few-shot проверяет, помогает ли демонстрация примеров базовой и дообученной модели."),
        ("Где хранятся данные и почему секреты не утекают?", "Журнал — SQLite data/runtime/service.db (в .gitignore), MLflow — mlflow/mlflow.db. Настройки и HF_TOKEN — только из переменных окружения/.env (в .gitignore); в репозитории лежит .env.example без секретов, веса базовой модели не коммитятся."),
    ]
    rows = [(q, a) for q, a in qa]
    add_table(doc, ["Вопрос", "Ответ"], rows, widths=[5.6, 11.8], font_size=8.0, first_col_bold=True)
    p(doc, "Конец отчёта. Все числа и ответы модели в документе получены из реальных артефактов проекта.", italic=True, size=8.5, color="595959", align="center")
