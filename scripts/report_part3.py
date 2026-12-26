"""Раздел отчёта: живая демонстрация (включая неудобные запросы)."""
from __future__ import annotations

from typing import Any

from report_data import CONFIG_LABELS, PROJECT_ROOT, SCREENSHOTS_DIR, ReportData
from report_docx import add_image, add_quote, add_table, bullets, h, p

# Качественные наблюдения по фактическим ответам живой демонстрации
# (scripts/collect_demo.py, прогон по 4 конфигурациям на 4 «неудобных» запросах).
DEMO_NOTES: dict[str, list[str]] = {
    "fraud": [
        "Дообученная модель (zero- и few-shot) точно извлекла все 6 полей: priority=критический "
        "(мошенничество и угроза заявлением в полицию), order_id=null (телефон +7 912 555-03-17 не принят "
        "за номер заказа), product=null, wants_refund=true.",
        "Базовая zero-shot занизила приоритет до «высокий» и придумала product=смартфон; базовая few-shot "
        "дополнительно ошиблась в тональности (позитивный) и wants_refund (false).",
    ],
    "negation": [
        "Дообученная модель в обоих режимах вернула category=возврат, wants_refund=false (корректно "
        "обработано отрицание «не хочу никакого возврата денег»), ORD-508909 и product=телевизор.",
        "Базовая zero-shot приняла обращение за оплату, поставила негативную тональность и подставила "
        "ORD-123456; few-shot исправила категорию и заказ, но дала sentiment=позитивный вместо нейтрального.",
    ],
    "return_question": [
        "Вопрос об условиях возврата — ловушка для wants_refund: дообученная модель в zero- и few-shot "
        "вернула wants_refund=false, priority=низкий, sentiment=нейтральный, order_id=null, product=смартфон.",
        "Базовая zero-shot поставила wants_refund=true, priority=средний, sentiment=позитивный и ORD-123456; "
        "базовая few-shot — priority=высокий, sentiment=негативный, ORD-123456 и wants_refund=true.",
    ],
    "double": [
        "Дообученная модель (zero- и few-shot) и базовая few-shot дали точный ответ: оплата / высокий / "
        "негативный / ORD-318704 / null / true.",
        "Базовая zero-shot занизила приоритет до «средний», подставила ORD-123456 и product=смартфон. Пример "
        "показывает, что few-shot частично компенсирует отсутствие адаптера на простых шаблонах, но на "
        "трудных случаях (мошенничество, вопрос о возврате) база в few-shot всё равно ошибается.",
    ],
}

RUN_ORDER = ("finetuned_zero", "finetuned_few", "base_zero", "base_few")


def _fmt_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _run_row(config_key: str, run: dict[str, Any]) -> list[str]:
    label = CONFIG_LABELS.get(config_key, config_key)
    if "error" in run:
        return [label, "ошибка: " + str(run["error"])[:120], "", "", "", "", "", "", ""]
    answer = run.get("answer") or {}
    latency = run.get("latency_ms")
    valid = f"{'да' if run.get('json_valid') else 'нет'} / {'да' if run.get('schema_valid') else 'нет'}"
    return [
        label,
        _fmt_value(answer.get("category")),
        _fmt_value(answer.get("priority")),
        _fmt_value(answer.get("sentiment")),
        _fmt_value(answer.get("order_id")),
        _fmt_value(answer.get("product")),
        _fmt_value(answer.get("wants_refund")),
        valid,
        f"{latency / 1000:.2f}" if isinstance(latency, (int, float)) else "—",
    ]


def build_demo(doc: Any, data: ReportData) -> None:
    """Раздел 6. Живая демонстрация."""
    h(doc, "6. Живая демонстрация (включая неудобные запросы)", 1)
    p(
        doc,
        "Демонстрация выполняется на реально запущенном сервисе: python scripts/start_all.py поднимает "
        "llama-server (8081), инференс (8000), мониторинг (8001), UI (8080) и MLflow (5000). В браузере "
        "открывается http://127.0.0.1:8080 — UI общается с инференсом и мониторингом только по HTTP.",
    )

    h(doc, "6.1. Сценарий показа (7 шагов)", 2)
    bullets(
        doc,
        [
            "Открыть UI: проверить бейджи статусов «Инференс · ok», «LoRA-адаптер загружен», «Мониторинг · ok» и панель мониторинга внизу.",
            "Мошенничество и телефон-дистрактор: вставить текст «Кто-то привязал свою карту к моему профилю и оплатил с неё заказ на 7 000 рублей… Для связи: +7 912 555-03-17.», выбрать «Дообученная (LoRA)» и «Zero-shot», нажать «Извлечь поля». Показать 6 карточек (критический приоритет, order_id=null, product=null, wants_refund=true), сырой JSON, время ответа, токены, валидность JSON/схемы, обновление истории.",
            "Вопрос об условиях возврата: вставить «Подскажите, пожалуйста, можно ли вернуть смартфон, купленный неделю назад, если упаковка вскрыта? И вернут ли деньги полностью?», переключить режим на «Few-shot» и извлечь поля — показать wants_refund=false, order_id=null и priority=низкий.",
            "Отрицание возврата: «Не хочу никакого возврата денег, я просто хочу обменять этот телевизор…» — проверить category=возврат и wants_refund=false (фактические ответы — в таблице 6.2.2).",
            "Сравнение с базой: вернуть текст про мошенничество, выбрать «Базовая» + «Zero-shot», извлечь — показать разницу с дообученной моделью (высокий вместо критического, product=смартфон).",
            "Сравнение 4 конфигураций: вставить «С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста.» и нажать «Сравнить 4 конфигурации» — таблица по 4 строкам (дообученная/базовая × zero/few-shot).",
            "Показать мониторинг (запросы, avg/p95, отказы, JSON/схема, разрез по конфигурациям), Prometheus http://127.0.0.1:8001/metrics, запуски в MLflow http://127.0.0.1:5000 и ошибку валидации при пустом вводе.",
        ],
        numbered=True,
    )
    add_image(doc, SCREENSHOTS_DIR / "01_ui_start.png", "Рис. 3. Стартовый экран UI «Тикет-Разбор»", 16.6)
    p(
        doc,
        "Ниже приведены фактические ответы, полученные живыми HTTP-запросами POST /extract (source=ui) "
        "на тех же текстах, что и в UI. В таблицах: «JSON/схема» — прошёл ли ответ проверку синтаксиса и схемы; "
        "время — полное время HTTP-запроса.",
        size=9.5,
    )

    h(doc, "6.2. Неудобные запросы: фактические ответы", 2)
    demo = data.demo
    if not demo or not demo.get("samples"):
        p(doc, "Файл data/runtime/demo_results.json не найден — демонстрационные ответы не подставлены.", italic=True)
        return
    p(doc, f"Живой прогон выполнен: {demo.get('generated_at')} (inference: {demo.get('inference_url')}).", size=8.5, color="595959")
    samples = demo["samples"]
    order = ["fraud", "negation", "return_question", "double"]
    for idx, key in enumerate(order, start=1):
        sample = samples.get(key)
        if not sample:
            continue
        h(doc, f"6.2.{idx}. {sample.get('title', key)}", 3)
        add_quote(doc, sample["text"], label="Текст обращения")
        p(doc, "Ожидаемое прочтение: " + sample.get("expected", "—"), italic=True, size=8.8, color="404040")
        runs = sample.get("runs", {})
        rows = [_run_row(cfg, runs[cfg]) for cfg in RUN_ORDER if cfg in runs]
        add_table(
            doc,
            ["Конфигурация", "category", "priority", "sentiment", "order_id", "product", "wants_refund", "JSON/схема", "Время, с"],
            rows,
            widths=[3.3, 1.75, 1.45, 1.55, 1.95, 1.7, 1.5, 1.55, 1.65],
            font_size=7.4,
            header_size=7.2,
            first_col_bold=True,
        )
        ok_runs = [r for r in runs.values() if "error" not in r]
        if ok_runs:
            n_json = sum(1 for r in ok_runs if r.get("json_valid"))
            n_schema = sum(1 for r in ok_runs if r.get("schema_valid"))
            p(
                doc,
                f"Технически: ответов {len(ok_runs)}, JSON валиден у {n_json}, схема валидна у {n_schema}. "
                "Содержательное сравнение полей — в таблице выше.",
                size=8.8,
                color="404040",
            )
        for note in DEMO_NOTES.get(key, []):
            p(doc, note, size=9.5)

    h(doc, "6.3. Скриншоты живой демонстрации", 2)
    shots = [
        ("02_ui_finetuned_zero_fraud.png", "Рис. 4. Дообученная модель, zero-shot: мошенничество и телефон-дистрактор"),
        ("04_ui_base_zero_fraud.png", "Рис. 5. Базовая модель, zero-shot: тот же запрос про мошенничество"),
        ("03_ui_finetuned_few_return_question.png", "Рис. 6. Дообученная модель, few-shot: вопрос об условиях возврата"),
        ("05b_ui_compare_full.png", "Рис. 7. Сравнение 4 конфигураций на двойном списании (полный экран)"),
        ("05_ui_compare_4_configs.png", "Рис. 8. Таблица сравнения 4 конфигураций крупным планом"),
        ("07_ui_validation_error.png", "Рис. 9. Валидация пустого ввода в UI"),
    ]
    for name, caption in shots:
        add_image(doc, SCREENSHOTS_DIR / name, caption, 16.6 if "05_ui" not in name else 15.5)
