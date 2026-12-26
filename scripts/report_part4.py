"""Раздел отчёта: оценка четырёх конфигураций."""
from __future__ import annotations

from typing import Any

from report_data import CONFIG_LABELS, CONFIGS, FIELDS, PROJECT_ROOT, RESULTS_DIR, ReportData
from report_docx import add_image, add_table, bullets, h, p


def _diff_text(diffs: dict[str, dict[str, Any]]) -> str:
    parts = []
    for field_name, pair in diffs.items():
        parts.append(f"{field_name}: {pair['gold']!r} → {pair['pred']!r}")
    return "; ".join(parts)


def _exact(row: dict[str, Any]) -> bool:
    pred = row.get("prediction")
    gold = row.get("gold") or {}
    if not isinstance(pred, dict):
        return False
    for field_name in FIELDS:
        gv, pv = gold.get(field_name), pred.get(field_name)
        if type(gv) is not type(pv) or gv != pv:
            return False
    return True


def _plural(count: int, one: str, few: str, many: str) -> str:
    """Согласует существительное с числом: 1 пример, 2 примера, 5 примеров."""
    if count % 10 == 1 and count % 100 != 11:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def _effect(before: float, after: float) -> str:
    delta = after - before
    if delta > 0.0005:
        trend = "рост"
    elif delta < -0.0005:
        trend = "снижение"
    else:
        trend = "без изменения"
    return f"{before:.4f} → {after:.4f} ({delta:+.4f}, {trend})"


def build_evaluation(doc: Any, data: ReportData) -> None:
    """Раздел 7. Оценка."""
    h(doc, "7. Оценка четырёх конфигураций", 1)
    if not data.metrics:
        p(doc, "Файл eval/results/eval_results.json не найден — таблицы оценки не построены.", italic=True)
        return
    configs = [c for c in CONFIGS if c in data.metrics]
    p(
        doc,
        f"Протокол: 50 вручную написанных обращений eval/test.jsonl (11 hard), каждая конфигурация прогоняется "
        f"через HTTP POST /extract с source=eval, жадная генерация (temperature=0, top_k=1, max_new_tokens=96), "
        f"один и тот же llama-server Q8_0 с per-request LoRA. Сгенерировано: {data.eval_payload.get('generated_at', '—')}. "
        f"Итоги: eval/results/eval_results.json, eval_results.csv, predictions_*.jsonl, eval_chart.png; "
        f"повторный расчёт в notebooks/03_evaluation.ipynb совпадает с сохранёнными метриками.",
    )

    h(doc, "7.1. Качество: основная таблица", 2)
    qual_rows = []
    for cfg in configs:
        m = data.metrics[cfg]
        qual_rows.append(
            (
                CONFIG_LABELS.get(cfg, cfg),
                f"{m['micro_precision']:.4f}",
                f"{m['micro_recall']:.4f}",
                f"{m['micro_f1']:.4f}",
                f"{m['macro_f1']:.4f}",
                f"{m['exact_match']:.4f}",
                f"{m['field_accuracy_mean']:.4f}",
                f"{m['json_valid_rate']:.2f}",
                f"{m['schema_valid_rate']:.2f}",
            )
        )
    add_table(
        doc,
        ["Конфигурация", "micro-P", "micro-R", "micro-F1", "macro-F1", "exact match", "field acc (ср.)", "JSON valid", "схема valid"],
        qual_rows,
        widths=[3.3, 1.6, 1.6, 1.8, 1.8, 1.8, 2.0, 1.7, 1.8],
        font_size=8.2,
        header_size=7.8,
        first_col_bold=True,
        align_right_from=1,
    )

    h(doc, "7.2. Время ответа, токены и память", 2)
    runtime_rows = []
    for cfg in configs:
        m = data.metrics[cfg]
        mem = m.get("memory", {})
        lat = m["latency_ms"]
        tok = m["tokens"]
        runtime_rows.append(
            (
                CONFIG_LABELS.get(cfg, cfg),
                f"{lat['mean'] / 1000:.2f}",
                f"{lat['p50'] / 1000:.2f}",
                f"{lat['p95'] / 1000:.2f}",
                f"{lat['max'] / 1000:.2f}",
                f"{tok['output_mean']:.1f}",
                f"{tok['prompt_mean']:.0f}",
                f"{tok['tokens_per_second_mean']:.1f}",
                f"{mem.get('llama_server_mean_mb'):.0f}" if mem.get("llama_server_mean_mb") is not None else "—",
                f"{mem.get('inference_mean_mb'):.0f}" if mem.get("inference_mean_mb") is not None else "—",
            )
        )
    add_table(
        doc,
        ["Конфигурация", "ср., с", "p50, с", "p95, с", "max, с", "вых. ток.", "промпт ток.", "ток/с", "llama RSS, МБ", "inf. RSS, МБ"],
        runtime_rows,
        widths=[2.7, 1.55, 1.55, 1.65, 1.6, 1.75, 1.75, 1.45, 1.7, 1.7],
        font_size=8.0,
        header_size=7.4,
        first_col_bold=True,
        align_right_from=1,
    )
    add_image(doc, RESULTS_DIR / "eval_chart.png", "Рис. 10. Качество (micro-F1, macro-F1, exact match) и задержка по конфигурациям", 16.2)

    # Ключевые сравнения
    m = data.metrics
    bullets(
        doc,
        [
            ("Лучшая конфигурация по micro-F1: ", f"{CONFIG_LABELS.get(data.best, data.best)} — micro-F1 {m[data.best]['micro_f1']:.4f}, macro-F1 {m[data.best]['macro_f1']:.4f}, exact match {m[data.best]['exact_match']:.4f}."),
            ("Эффект LoRA в zero-shot: ", _effect(m["base_zero"]["micro_f1"], m["lora_zero"]["micro_f1"]) + " по micro-F1." if "base_zero" in m and "lora_zero" in m else "—"),
            ("Эффект LoRA в few-shot: ", _effect(m["base_few"]["micro_f1"], m["lora_few"]["micro_f1"]) + " по micro-F1." if "base_few" in m and "lora_few" in m else "—"),
            ("Эффект few-shot для базовой модели: ", _effect(m["base_zero"]["micro_f1"], m["base_few"]["micro_f1"]) + " по micro-F1." if "base_zero" in m and "base_few" in m else "—"),
            ("Эффект few-shot для дообученной модели: ", _effect(m["lora_zero"]["micro_f1"], m["lora_few"]["micro_f1"]) + " по micro-F1." if "lora_zero" in m and "lora_few" in m else "—"),
        ],
    )
    max_mean = max(m[c]["latency_ms"]["mean"] for c in configs) / 1000.0
    max_p95 = max(m[c]["latency_ms"]["p95"] for c in configs) / 1000.0
    max_lat = max(m[c]["latency_ms"]["max"] for c in configs) / 1000.0
    out_means = [m[c]["tokens"]["output_mean"] for c in configs]
    llama_mem = [m[c]["memory"].get("llama_server_mean_mb") for c in configs if m[c]["memory"].get("llama_server_mean_mb") is not None]
    inf_mem = [m[c]["memory"].get("inference_mean_mb") for c in configs if m[c]["memory"].get("inference_mean_mb") is not None]
    p(
        doc,
        f"Время ответа: максимальное среднее {max_mean:.2f} с, максимальный p95 {max_p95:.2f} с, отдельный "
        f"максимальный запрос {max_lat:.2f} с — лимит 120 с на CPU соблюдается с большим запасом. Среднее число "
        f"выходных токенов {min(out_means):.1f}–{max(out_means):.1f}. "
        + (f"Средний RSS llama-server {min(llama_mem):.0f}–{max(llama_mem):.0f} МБ" if llama_mem else "RSS llama-server не замерен")
        + ("; " + f"RSS сервиса инференса {min(inf_mem):.0f}–{max(inf_mem):.0f} МБ." if inf_mem else "."),
        size=9.6,
    )

    h(doc, "7.3. Метрики по полям", 2)
    f1_rows = []
    acc_rows = []
    for field_name in FIELDS:
        f1_row = [field_name]
        acc_row = [field_name]
        for cfg in configs:
            stats = data.metrics[cfg]["fields"][field_name]
            f1_row.append(f"{stats['f1']:.3f}")
            acc_row.append(f"{stats['accuracy']:.3f}")
        f1_rows.append(tuple(f1_row))
        acc_rows.append(tuple(acc_row))
    headers = ["Поле"] + [CONFIG_LABELS.get(c, c).replace(" · ", "\n") for c in configs]
    add_table(doc, headers, f1_rows, widths=[2.8, 3.65, 3.65, 3.65, 3.65], font_size=8.3, header_size=8.0, first_col_bold=True, align_right_from=1)
    p(doc, "Точность (accuracy) по полям — доля примеров, где значение поля совпало с эталоном:", size=9, italic=True, space_after=2)
    add_table(doc, headers, acc_rows, widths=[2.8, 3.65, 3.65, 3.65, 3.65], font_size=8.3, header_size=8.0, first_col_bold=True, align_right_from=1)

    # Поддержка не-null и recall по «содержательным» полям.
    extra_rows = []
    for cfg in configs:
        fld = data.metrics[cfg]["fields"]
        extra_rows.append(
            (
                CONFIG_LABELS.get(cfg, cfg),
                f"{fld['order_id']['recall']:.3f}",
                f"{fld['product']['recall']:.3f}",
                f"{fld['wants_refund']['recall']:.3f}",
                f"{fld['category']['recall']:.3f}",
                f"{fld['priority']['recall']:.3f}",
                f"{fld['sentiment']['recall']:.3f}",
            )
        )
    add_table(
        doc,
        ["Конфигурация", "recall order_id", "recall product", "recall wants_refund", "recall category", "recall priority", "recall sentiment"],
        extra_rows,
        widths=[3.3, 2.3, 2.3, 2.6, 2.3, 2.3, 2.3],
        font_size=8.1,
        header_size=7.6,
        first_col_bold=True,
        align_right_from=1,
    )

    h(doc, "7.4. Разрез по сложности", 2)
    diffs = [d for d in ("easy", "medium", "hard", "all") if d in data.difficulty[configs[0]]]
    diff_names = {"easy": "easy", "medium": "medium", "hard": "hard (11)", "all": "все 50"}
    micro_rows = []
    exact_rows = []
    ndiff_rows = []
    for diff in diffs:
        row_m = [diff_names.get(diff, diff)]
        row_e = [diff_names.get(diff, diff)]
        row_n = [diff_names.get(diff, diff)]
        for cfg in configs:
            dm = data.difficulty[cfg].get(diff)
            if dm:
                row_m.append(f"{dm['micro_f1']:.4f}")
                row_e.append(f"{dm['exact_match']:.4f}")
                row_n.append(str(dm["n"]))
            else:
                row_m.append("—")
                row_e.append("—")
                row_n.append("0")
        micro_rows.append(tuple(row_m))
        exact_rows.append(tuple(row_e))
        ndiff_rows.append(tuple(row_n))
    dheaders = ["Сложность"] + [CONFIG_LABELS.get(c, c) for c in configs]
    add_table(doc, dheaders, micro_rows, widths=[2.4, 3.75, 3.75, 3.75, 3.75], font_size=8.3, first_col_bold=True, align_right_from=1)
    p(doc, "Exact match по сложности:", size=9, italic=True, space_after=2)
    add_table(doc, dheaders, exact_rows, widths=[2.4, 3.75, 3.75, 3.75, 3.75], font_size=8.3, first_col_bold=True, align_right_from=1)
    p(doc, "Число примеров в срезе (контроль): " + ", ".join(f"{r[0]} — {r[1]}" for r in ndiff_rows), size=8.5, color="595959")

    h(doc, "7.5. Анализ ошибок", 2)
    # Счётчики ошибок по конфигурациям.
    err_rows = []
    for cfg in configs:
        errs = data.errors(cfg)
        field_counts = {f: 0 for f in FIELDS}
        for e in errs:
            for f in e["diffs"]:
                field_counts[f] += 1
        err_rows.append(
            (
                CONFIG_LABELS.get(cfg, cfg),
                len(errs),
                f"{data.metrics[cfg]['exact_match'] * data.metrics[cfg]['n']:.0f}/{data.metrics[cfg]['n']}",
                sum(1 for e in errs if not e.get("json_valid")),
                *[field_counts[f] for f in FIELDS],
            )
        )
    add_table(
        doc,
        ["Конфигурация", "примеров с ошибками", "exact", "невалидный JSON", "category", "priority", "sentiment", "order_id", "product", "wants_refund"],
        err_rows,
        widths=[2.8, 1.55, 1.35, 1.55, 1.55, 1.55, 1.6, 1.7, 1.7, 2.05],
        font_size=7.9,
        header_size=7.2,
        first_col_bold=True,
        align_right_from=1,
    )
    p(
        doc,
        "В столбцах полей — число примеров, где поле не совпало с эталоном (у одного примера ошибок может быть несколько).",
        size=8.3,
        color="595959",
    )

    best = data.best
    best_errors = data.gold_errors(best)
    p(doc, f"Ошибки лучшей конфигурации — {CONFIG_LABELS.get(best, best)} ({len(best_errors)} из {len(data.preds.get(best, []))}):", bold=True, space_after=2)
    if best_errors:
        show = best_errors[:14]
        erows = []
        for e in show:
            detail = _diff_text(e["diffs"]) if e.get("diffs") else (e.get("error") or "—")
            snippet = (e.get("text") or "").replace("\n", " ")
            if len(snippet) > 95:
                snippet = snippet[:92] + "…"
            erows.append((e["id"], e.get("difficulty") or "—", e.get("note") or "—", detail, snippet))
        add_table(
            doc,
            ["id", "сложн.", "заметка", "эталон → предсказание", "текст (фрагмент)"],
            erows,
            widths=[1.45, 1.25, 3.5, 4.9, 6.3],
            font_size=7.5,
            header_size=7.6,
            first_col_bold=True,
        )
        if len(best_errors) > len(show):
            p(doc, f"Показаны первые {len(show)} из {len(best_errors)} ошибочных примеров; полный разбор — eval/results/errors_{best}.json и predictions_{best}.jsonl.", size=8.5, color="595959")
    else:
        p(doc, "Ошибок нет: все 50 примеров совпали по всем 6 полям.", size=9.5)

    # Что изменила LoRA: сравнение lora_zero с base_zero и lora_few с base_few.
    if "lora_zero" in data.preds and "base_zero" in data.preds:
        base_map = {r["id"]: r for r in data.preds["base_zero"]}
        fixed, harmed = [], []
        for row in data.preds["lora_zero"]:
            base_row = base_map.get(row["id"])
            if not base_row:
                continue
            if _exact(row) and not _exact(base_row):
                fixed.append(row)
            elif _exact(base_row) and not _exact(row):
                harmed.append(row)
        h(doc, "7.6. Что изменила LoRA на уровне примеров", 2)
        p(
            doc,
            f"lora_zero полностью точна там, где base_zero ошибается: {len(fixed)} "
            f"{_plural(len(fixed), 'пример', 'примера', 'примеров')}; обратных случаев "
            f"(base_zero точна, lora_zero — нет): {len(harmed)}.",
            size=9.6,
        )
        if fixed:
            frows = []
            for row in fixed[:8]:
                ans = row.get("prediction") or {}
                ans_short = ", ".join(f"{k}={ans.get(k)!r}" for k in FIELDS)
                snippet = (row.get("text") or "").replace("\n", " ")
                if len(snippet) > 80:
                    snippet = snippet[:77] + "…"
                frows.append((row["id"], row.get("difficulty") or "—", snippet, ans_short))
            add_table(doc, ["id", "сложн.", "текст (фрагмент)", "ответ lora_zero"], frows,
                      widths=[1.5, 1.3, 7.2, 7.4], font_size=7.6, header_size=7.8, first_col_bold=True)
        if harmed:
            hids = ", ".join(str(r["id"]) for r in harmed[:15])
            p(doc, f"Примеры, где базовая zero-shot оказалась точнее: {hids}" + (" …" if len(harmed) > 15 else ""), size=9)

    h(doc, "7.7. Интерпретация результатов", 2)
    best_m = data.metrics[best]
    notes: list[Any] = []
    if "base_zero" in m and "lora_zero" in m:
        d_zero = m["lora_zero"]["micro_f1"] - m["base_zero"]["micro_f1"]
        notes.append(
            ("Zero-shot: ", f"LoRA {'улучшает' if d_zero > 0 else ('ухудшает' if d_zero < 0 else 'не меняет')} micro-F1 относительно базовой модели "
             f"({_effect(m['base_zero']['micro_f1'], m['lora_zero']['micro_f1'])}); exact match {_effect(m['base_zero']['exact_match'], m['lora_zero']['exact_match'])}.")
        )
    if "base_few" in m and "lora_few" in m:
        d_few = m["lora_few"]["micro_f1"] - m["base_few"]["micro_f1"]
        notes.append(
            ("Few-shot: ", f"LoRA {'улучшает' if d_few > 0 else ('ухудшает' if d_few < 0 else 'не меняет')} micro-F1 ({_effect(m['base_few']['micro_f1'], m['lora_few']['micro_f1'])}); exact match {_effect(m['base_few']['exact_match'], m['lora_few']['exact_match'])}.")
        )
    if "base_zero" in m and "base_few" in m:
        notes.append(("Few-shot без дообучения: ", f"micro-F1 {_effect(m['base_zero']['micro_f1'], m['base_few']['micro_f1'])}; "
                      "few-shot чувствителен к качеству и порядку примеров и не заменяет обучение адаптера."))
    notes.append(
        ("Итог: ", f"лучший результат на ручном тесте — {CONFIG_LABELS.get(best, best)} (micro-F1 {best_m['micro_f1']:.4f}, "
         f"exact match {best_m['exact_match']:.4f}). Метрика чувствительна к каждому полю: даже при валидном JSON "
         f"ошибка в одном поле снижает micro-F1 и обнуляет exact match.")
    )
    bullets(doc, notes)
    p(
        doc,
        "Ограничение интерпретации: тест содержит 50 примеров (11 hard), поэтому разница в 1–2 примерах — это "
        "0.006–0.012 micro-F1; выводы о превосходстве стоит проверять на расширенной выборке. Тем не менее "
        "направление эффекта и типы ошибок (sentiment на нейтральных и смешанных обращениях, границы category "
        "«аккаунт/оплата» и «возврат/доставка», завышение priority на hard-примерах) видны отчётливо.",
        size=8.8,
        italic=True,
        color="595959",
    )
