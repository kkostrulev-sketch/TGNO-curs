"""Разделы отчёта: титул, содержание, резюме, задача и метрика, архитектура."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from report_data import CONFIG_LABELS, FIELDS, PROJECT_ROOT, ReportData
from report_docx import (
    ACCENT, CONTENT_WIDTH_CM, DARK, MUTED, add_code, add_image, add_quote, add_table,
    bullets, h, p, page_break, rich, set_run_font, setup_document,
)


def _plural(count: int, one: str, few: str, many: str) -> str:
    """Согласует существительное с числом: 1 тест, 2 теста, 5 тестов."""
    if count % 10 == 1 and count % 100 != 11:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def fmt(value: Any, digits: int = 3, dash: str = "—") -> str:
    """Форматирует число для отчёта."""
    if value is None:
        return dash
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def build_cover(doc: Any, data: ReportData) -> None:
    """Титульная страница."""
    for _ in range(4):
        doc.add_paragraph()
    p(doc, "КУРСОВОЙ ПРОЕКТ", bold=True, size=12, color=ACCENT, align="center", space_after=6)
    p(doc, "Тикет-Разбор", bold=True, size=34, color=DARK, align="center", space_after=2)
    p(
        doc,
        "Структурированное извлечение полей из обращений в поддержку\nна дообученной LoRA-модели Qwen3-0.6B-Base",
        bold=True,
        size=15,
        color="333333",
        align="center",
        space_after=14,
    )
    p(
        doc,
        "Пояснительная записка, результаты обучения и оценки, живая демонстрация",
        italic=True,
        size=11,
        color=MUTED,
        align="center",
        space_after=26,
    )

    best = data.best if data.metrics else None
    best_metric = data.metrics.get(best, {}) if best else {}
    rows = [
        ("Задача", "Извлечение JSON из 6 полей: category, priority, sentiment, order_id, product, wants_refund"),
        ("Базовая модель", "Qwen/Qwen3-0.6B-Base (606 142 464 параметра); CPU-инференс GGUF Q8_0 + LoRA GGUF"),
        ("Дообучение", "LoRA: r=16, α=32, dropout=0.05; PEFT + TRL SFTTrainer, completion_only_loss=True"),
        ("Сравнение", "4 конфигурации: base/lora × zero-shot/few-shot; 50 вручную написанных тестовых обращений"),
        ("Главная метрика", "field-level micro-F1 по парам «поле=значение» (включая null)"),
    ]
    if best_metric:
        rows.append(
            (
                "Лучший результат",
                f"{CONFIG_LABELS.get(best, best)}: micro-F1 = {best_metric.get('micro_f1', 0):.4f}, "
                f"exact match = {best_metric.get('exact_match', 0):.4f}",
            )
        )
    add_table(doc, ["Параметр", "Значение"], rows, widths=[3.6, 13.6], font_size=8.8, first_col_bold=True)
    for _ in range(2):
        doc.add_paragraph()
    p(doc, "Выполнил: Кострулев Константин", size=11, align="center", space_after=2)
    p(doc, "Декабрь 2026", size=10.5, color=MUTED, align="center", space_after=0)
    page_break(doc)


def build_toc(doc: Any) -> None:
    """Ручное содержание (не требует обновления полей Word)."""
    h(doc, "Содержание", 2)
    items = [
        "1. Краткое резюме",
        "2. Задача и метрика",
        "3. Архитектура и компоненты",
        "4. Данные и подготовка промптов",
        "5. Обучение LoRA-адаптера",
        "6. Живая демонстрация (включая неудобные запросы)",
        "7. Оценка четырёх конфигураций",
        "8. MLflow и мониторинг",
        "9. Разбор файла inference/app/parser.py и небольшое изменение",
        "10. Воспроизводимость, тесты и ограничения",
        "11. Выводы и ответы на возможные вопросы",
    ]
    for item in items:
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(3)
        para.paragraph_format.left_indent = Cm(0.4)
        set_run_font(para.add_run(item), size=10.5)
    page_break(doc)


def build_summary(doc: Any, data: ReportData) -> None:
    """Раздел 1. Краткое резюме."""
    h(doc, "1. Краткое резюме", 1)
    p(
        doc,
        "Разработан и проверен сервис «Тикет-Разбор», который по русскоязычному обращению клиента "
        "в поддержку магазина электроники возвращает один JSON-объект из шести полей. В основе — "
        "компактная Qwen3-0.6B-Base, дообученная LoRA-адаптером (PEFT + TRL SFTTrainer) и запускаемая "
        "на CPU через llama.cpp (GGUF Q8_0 + LoRA GGUF). Сервис разделён на четыре выделенных компонента: "
        "веб-интерфейс, инференс, хранилище SQLite и контур MLflow/мониторинга; UI общается с инференсом "
        "и мониторингом только по HTTP.",
    )
    rows: list[list[Any]] = []
    if data.train_summary:
        ts = data.train_summary
        rows.append(["Обучение", f"1 эпоха, {ts.get('train_steps_total')} шагов, эффективный батч {int(ts.get('batch_size', 1)) * int(ts.get('grad_accum', 4))}"])
        rows.append(["Время обучения", f"{ts.get('train_runtime_sec', 0):.0f} с ({ts.get('train_runtime_sec', 0) / 60:.1f} мин)"])
        rows.append(["Loss", f"train = {ts.get('final_train_loss')}, val = {ts.get('final_eval_loss')}"])
        rows.append(["Точность токенов на val", f"{ts.get('final_eval_token_accuracy')}"])
        rows.append(["Обучаемые параметры", f"{ts.get('trainable_params', 0):,} из {ts.get('total_params', 0):,} ({100 * ts.get('trainable_params', 0) / max(1, ts.get('total_params', 1)):.3f}%)"])
    if data.metrics:
        best = data.best
        bm = data.metrics[best]
        rows.append(["Лучшая конфигурация", f"{CONFIG_LABELS.get(best, best)} — micro-F1 {bm['micro_f1']:.4f}, exact match {bm['exact_match']:.4f}"])
        if "base_zero" in data.metrics and "lora_zero" in data.metrics:
            rows.append(["Эффект LoRA (zero-shot)", f"{data.metrics['base_zero']['micro_f1']:.4f} → {data.metrics['lora_zero']['micro_f1']:.4f} ({data.metrics['lora_zero']['micro_f1'] - data.metrics['base_zero']['micro_f1']:+.4f})"])
        if "base_few" in data.metrics and "lora_few" in data.metrics:
            rows.append(["Эффект LoRA (few-shot)", f"{data.metrics['base_few']['micro_f1']:.4f} → {data.metrics['lora_few']['micro_f1']:.4f} ({data.metrics['lora_few']['micro_f1'] - data.metrics['base_few']['micro_f1']:+.4f})"])
        max_mean = max(m["latency_ms"]["mean"] for m in data.metrics.values()) / 1000.0
        max_p95 = max(m["latency_ms"]["p95"] for m in data.metrics.values()) / 1000.0
        rows.append(["Задержка CPU", f"максимальное среднее {max_mean:.2f} с, максимальный p95 {max_p95:.2f} с (лимит 120 с)"])
    if data.gguf_mb:
        rows.append(["Адаптер в репозитории", f"artifacts/lora_adapter.gguf — {data.gguf_mb:.2f} МБ (веса базовой модели не коммитятся)"])
    rows.append(["Проверка", f"{data.tests_total} {_plural(data.tests_total, 'модульный тест', 'модульных теста', 'модульных тестов')} pytest (парсер, промпты, SQLite, API, UI, мониторинг, метрики)"])
    add_table(doc, ["Показатель", "Значение"], rows, widths=[4.6, 12.8], font_size=8.8, first_col_bold=True)

    p(doc, "Что входит в поставку:", bold=True, space_after=2)
    bullets(
        doc,
        [
            ("Данные: ", "data/train.jsonl (1600), data/val.jsonl (200), ручной тест eval/test.jsonl (50, из них 11 hard), генератор data/generate_dataset.py."),
            ("Обучение: ", "training/train_lora.py (PEFT + TRL, FP32 + gradient checkpointing, MLflow), сохранённый адаптер и его GGUF-версия."),
            ("Инференс: ", "inference/ (FastAPI, промпты zero/few-shot, парсер без «ремонта» JSON, схема, клиент llama-server с per-request LoRA)."),
            ("Хранение и мониторинг: ", "storage/ (SQLite WAL, метрики), monitor/ (JSON-сводка и Prometheus), MLflow-эксперимент support-extraction."),
            ("UI: ", "ui/ — «Тикет-Разбор» с вводом обращения, сравнением 4 конфигураций, историей и панелью мониторинга; только HTTP к API."),
            ("Оценка и отчётность: ", "eval/run_eval.py, три ноутбука с выводами, скриншоты, README, Mermaid-схема, Word-отчёт и Docker-артефакты."),
        ],
    )
    p(
        doc,
        "Ниже все числа обучения и оценки взяты из фактических артефактов запуска: "
        "artifacts/lora_adapter/train_summary.json, train_log_history.json, eval/results/eval_results.json, "
        "predictions_*.jsonl и mlflow/experiments.json.",
        italic=True,
        size=9,
        color=MUTED,
    )


def build_task(doc: Any, data: ReportData) -> None:
    """Раздел 2. Задача и метрика."""
    h(doc, "2. Задача и метрика", 1)
    h(doc, "2.1. Постановка задачи", 2)
    p(
        doc,
        "Вход — текст обращения клиента в поддержку магазина электроники (русский язык, до 4000 символов). "
        "Выход — один JSON-объект с шестью полями в фиксированном порядке ключей: "
        "category → priority → sentiment → order_id → product → wants_refund.",
    )
    rows = [
        ("category", "оплата, доставка, возврат, техническая_поддержка, аккаунт", "Главная цель обращения; деньги за товар/брак и обмен — «возврат», списание/платёж — «оплата»"),
        ("priority", "низкий, средний, высокий, критический", "Правила в инструкции: высокий — двойное списание, заказ не пришёл, задержка >10 дней, срыв срока, задержка возврата денег; критический — угроза безопасности/мошенничество/взлом/полиция/суд"),
        ("sentiment", "негативный, нейтральный, позитивный", "Жалоба, раздражение, сарказм — негативный; вежливые слова не делают жалобу позитивной"),
        ("order_id", "ORD-123456 или null", "Только 6 цифр после «заказ / № / # / ORD»; телефоны, даты, суммы — не номер заказа"),
        ("product", "смартфон, ноутбук, наушники, умные_часы, планшет, телевизор или null", "Товар, названный в обращении, с учётом падежей; «телефон» → смартфон"),
        ("wants_refund", "true / false", "true только при явной просьбе вернуть деньги; обмен, вопрос о возврате, возврат товара без просьбы денег — false"),
    ]
    add_table(doc, ["Поле", "Допустимые значения", "Правило"], rows, widths=[2.6, 4.8, 10.0], font_size=8.2, first_col_bold=True)
    p(
        doc,
        "Модель не переписывает ответ целиком: промпт заканчивается префиксом {\"category\":, поэтому "
        "она лишь дописывает хвост JSON. Это фиксирует порядок ключей, убирает вступления и позволяет "
        "обучать LoRA только на completion-токенах (completion_only_loss=True).",
        size=9.8,
    )

    h(doc, "2.2. Метрика", 2)
    p(
        doc,
        "Основная метрика — field-level micro-F1 по парам «поле=значение», включая null. Для каждого примера "
        "эталон задаёт 6 пар (например, product=null — полноценная пара), а предсказание — пары по присутствующим "
        "ключам ответа. Невалидный JSON не даёт предсказанных пар и не «ремонтируется».",
    )
    add_code(
        doc,
        "G = множество эталонных пар (6 пар)        P = множество предсказанных пар\n"
        "TP = |P ∩ G|    FP = |P \\ G|    FN = |G \\ P|\n\n"
        "Precision = TP / (TP + FP)      Recall = TP / (TP + FN)\n"
        "F1 = 2 · Precision · Recall / (Precision + Recall)\n\n"
        "micro-F1 = F1(ΣTP, ΣFP, ΣFN) по всем 50 примерам и 6 полям\n"
        "macro-F1 = (1/6) · Σ_field F1(поле как класс «значение совпало»)\n"
        "exact_match = доля примеров, где все 6 полей совпали с учётом типов (true ≠ 1, null ≠ отсутствие ключа)",
        caption="Формулы метрик (eval/metrics.py)",
    )
    bullets(
        doc,
        [
            ("micro-F1 — главная: ", "каждое неверное, пропущенное или лишнее поле штрафуется; невалидный JSON обнуляет вклад примера в TP."),
            ("macro-F1 и per-field accuracy/F1: ", "показывают, какие поля даются хуже (обычно order_id, product, wants_refund)."),
            ("exact_match: ", "доля полностью правильных JSON — удобная «строгая» метрика для сравнения конфигураций."),
            ("json_valid_rate / schema_valid_rate / error_rate: ", "техническое качество: найден ли JSON, все ли 6 полей присутствуют и допустимы, не было ли HTTP-ошибок."),
            ("Задержка: ", "полное время HTTP-запроса POST /extract (mean, p50, p95, max), мс; отдельно время генерации llama.cpp."),
            ("Токены: ", "среднее число выходных токенов (output_tokens), среднее число токенов промпта, токенов в секунду."),
            ("Память: ", "средний и пиковый RSS процессов llama-server и сервиса инференса (МБ), замер через psutil во время прогона."),
        ],
    )
    h(doc, "2.3. Тестовый набор и четыре конфигурации", 2)
    p(
        doc,
        "Тестовый набор eval/test.jsonl — 50 обращений, написанных и размеченных вручную (не синтетика): "
        "16 easy, 23 medium, 11 hard. Hard-примеры (test-010, test-019, test-020, test-026, test-028, test-030, "
        "test-033, test-034, test-045, test-049, test-050) проверяют мошенничество с телефоном-дистрактором, "
        "отрицание возврата, вопрос об условиях возврата без требования денег, срыв важного срока, падежи "
        "«умных часов», «верните» без денег, смежные категории «аккаунт/оплата» и длинный многотемный тикет.",
    )
    add_table(
        doc,
        ["Конфигурация", "Модель", "Промпт", "Смысл сравнения"],
        [
            ("base_zero", "Qwen3-0.6B-Base Q8_0", "инструкция + обращение + префикс", "Базовая модель без примеров"),
            ("base_few", "Qwen3-0.6B-Base Q8_0", "инструкция + 4 примера + обращение + префикс", "Помогает ли few-shot без дообучения"),
            ("lora_zero", "Qwen3-0.6B-Base Q8_0 + LoRA", "инструкция + обращение + префикс", "Эффект LoRA в целевом формате обучения"),
            ("lora_few", "Qwen3-0.6B-Base Q8_0 + LoRA", "инструкция + 4 примера + обращение + префикс", "Совместим ли адаптер с few-shot"),
        ],
        widths=[2.2, 4.3, 6.4, 4.5],
        font_size=8.2,
        first_col_bold=True,
    )


def build_architecture(doc: Any, data: ReportData) -> None:
    """Раздел 3. Архитектура."""
    h(doc, "3. Архитектура и компоненты", 1)
    p(
        doc,
        "Схема (Mermaid-исходник — docs/architecture.mmd, PNG-рендер — docs/architecture.png) показывает "
        "четыре выделенных компонента и внешние по отношению к ним llama-server и MLflow.",
    )
    add_image(doc, PROJECT_ROOT / "docs" / "architecture.png", "Рис. 1. Архитектура сервиса «Тикет-Разбор»", 17.2)

    add_table(
        doc,
        ["Компонент", "Каталог / порт", "Ответственность", "Взаимодействие"],
        [
            ("Интерфейс (UI)", "ui/ · 8080", "Ввод обращения, выбор модели и промпта, карточки 6 полей, сырой ответ, история, мониторинг, сравнение 4 конфигураций", "Только HTTP: /api/* → инференс (8000) и мониторинг (8001). Не импортирует их код и не обращается к БД"),
            ("Инференс", "inference/ · 8000", "Сборка промпта zero/few-shot, вызов llama-server, парсинг и нормализация JSON, проверка схемы, запись в журнал", "HTTP к llama-server (8081): /completion, /lora-adapters, /health; SQLite (запись) через storage/"),
            ("Хранение", "storage/ · —", "SQLite (WAL): таблица requests, репозиторий insert/get/list/count/fetch/delete, расчёт сводных метрик и перцентилей", "Библиотека без FastAPI; используется инференсом (запись), мониторингом (чтение), eval и тестами"),
            ("MLflow / мониторинг", "monitor/ · 8001; mlflow · 5000", "JSON-сводка /metrics/summary, Prometheus /metrics; MLflow tracking эксперимента support-extraction", "Мониторинг читает SQLite; MLflow-сервер показывает запуски обучения/оценки; UI ходит в мониторинг по HTTP"),
        ],
        widths=[2.5, 2.7, 6.4, 5.8],
        font_size=7.9,
        first_col_bold=True,
    )

    h(doc, "3.1. Путь запроса", 2)
    bullets(
        doc,
        [
            "Браузер отправляет обращение в UI (POST /api/extract); UI проксирует его в инференс (POST /extract), принудительно ставя source=ui.",
            "Инференс собирает промпт: компактная русская инструкция (≈465 токенов) + обращение + «Ответ (JSON):\\n{\"category\":»; в few-shot между инструкцией и обращением добавляются 4 фиксированных примера.",
            "llama-server генерирует продолжение жадно: temperature=0, top_k=1, top_p=1.0, repeat_penalty=1.05, max_new_tokens=96, cache_prompt=true (кэш общего префикса).",
            "Для дообученной модели в тело /completion передаётся \"lora\": [{\"id\": 0, \"scale\": 1.0}], для базовой — \"lora\": [{\"id\": 0, \"scale\": 0.0}]: адаптер применяется или отключается per-request, без гонок и перезапуска сервера. Поле передаётся всегда, поскольку llama-server по умолчанию применяет загруженный через --lora адаптер ко всем запросам; без явного scale=0.0 базовая модель фактически работала бы с адаптером (это выявлено при живой проверке до оценки).",
            "Инференс приклеивает префикс {\"category\": к ответу, извлекает первый сбалансированный JSON-объект, нормализует допустимые варианты (123456 → ORD-123456, умные часы → умные_часы, «да» → true), проверяет схему. Синтаксически невалидный JSON не исправляется.",
            "Запись (текст, вариант, режим, source, ответ, поля, json_valid, schema_valid, ошибка, задержки, токены) сохраняется в SQLite. UI сразу обновляет историю, мониторинг и статусы.",
            "Мониторинг читает SQLite и отдаёт сводку; eval-запросы (source=eval) по умолчанию исключаются из живой сводки, чтобы 200 запросов оценки не искажали эксплуатационные метрики.",
        ],
        numbered=True,
    )

    h(doc, "3.2. HTTP API", 2)
    add_table(
        doc,
        ["Сервис", "Метод и путь", "Назначение"],
        [
            ("UI :8080", "GET /", "Одностраничный интерфейс «Тикет-Разбор» (index.html, styles.css, app.js)"),
            ("UI :8080", "GET /api/health", "Проверка UI + доступности инференса и мониторинга (только HTTP)"),
            ("UI :8080", "GET /api/config", "Прокси GET /config инференса"),
            ("UI :8080", "POST /api/extract", "Прокси POST /extract (source принудительно = ui)"),
            ("UI :8080", "GET /api/history?limit=8", "Прокси GET /requests инференса"),
            ("UI :8080", "GET /api/monitor/summary", "Прокси GET /metrics/summary мониторинга"),
            ("UI :8080", "GET /api/monitor/prometheus", "Прокси GET /metrics (Prometheus)"),
            ("Инференс :8000", "GET /health", "Статус сервиса, готовность llama.cpp, загружен ли LoRA-адаптер"),
            ("Инференс :8000", "GET /config", "Варианты модели/промпта, схема полей, значения по умолчанию"),
            ("Инференс :8000", "POST /extract", "Извлечение полей; тело: text, model_variant (finetuned|base), prompt_mode (zero|few), source"),
            ("Инференс :8000", "GET /requests, /requests/{id}", "Журнал запросов (include_eval=false по умолчанию)"),
            ("Мониторинг :8001", "GET /metrics/summary", "JSON-сводка: запросы, ошибки, avg/p50/p95, токены, доли valid, разрез по конфигурациям"),
            ("Мониторинг :8001", "GET /metrics", "Метрики в текстовом формате Prometheus 0.0.4"),
        ],
        widths=[2.6, 4.8, 10.0],
        font_size=8.0,
        first_col_bold=True,
    )

    h(doc, "3.3. Ключевые технические решения", 2)
    bullets(
        doc,
        [
            ("Единый промпт для обучения и инференса. ", "inference/app/prompts.py не зависит от FastAPI и используется train_lora.py, run_eval.py и сервисом — формат не может разойтись между этапами."),
            ("Per-request LoRA. ", "Один llama-server обслуживает и базовую, и дообученную модель; переключение не требует перезапуска и не ломает параллельные запросы."),
            ("Жадная генерация. ", "temperature=0, top_k=1 обеспечивают воспроизводимость сравнения конфигураций на 50 тестовых примерах."),
            ("Хранение без ORM. ", "SQLite в WAL-режиме и стандартный sqlite3; схема — storage/schema.sql, индексы по created_at/source/model_variant."),
            ("Секреты — только через окружение. ", ".env в .gitignore; в репозитории есть .env.example; HF_TOKEN не логируется и не коммитится."),
            ("Ошибки не теряются. ", "HTTP 502 (ошибка llama.cpp) и 503 (LoRA не загружен) записываются в журнал с request_id, а UI показывает понятное сообщение."),
        ],
    )
