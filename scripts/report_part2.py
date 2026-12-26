"""Разделы отчёта: данные и обучение LoRA."""
from __future__ import annotations

from collections import Counter
from typing import Any

from report_data import ADAPTER_DIR, ARTIFACTS, PROJECT_ROOT, ReportData, distribution_text
from report_docx import add_code, add_image, add_quote, add_table, bullets, h, p


def _difficulty_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(r.get("difficulty", "—")) for r in rows))


def build_data(doc: Any, data: ReportData) -> None:
    """Раздел 4. Данные."""
    h(doc, "4. Данные и подготовка промптов", 1)
    h(doc, "4.1. Наборы данных", 2)
    diff = _difficulty_counts(data.test_rows)
    hard_ids = ", ".join(r["id"] for r in data.test_rows if r.get("difficulty") == "hard")
    rows = [
        ("Train", "data/train.jsonl", len(data.train_rows), "Синтетика: data/generate_dataset.py (шаблоны по категориям, товарам с падежами, приоритетам, тональностям, номерам заказов и ловушкам)", "Обучение LoRA"),
        ("Val", "data/val.jsonl", len(data.val_rows), "Тот же генератор, другие seed/шаблоны; пересечений текстов с train нет", "Контроль переобучения (eval loss, token accuracy)"),
        ("Test", "eval/test.jsonl", len(data.test_rows), f"Написаны и размечены вручную: easy={diff.get('easy', 0)}, medium={diff.get('medium', 0)}, hard={diff.get('hard', 0)}; у каждого id, text, label, difficulty, note", "Сравнение 4 конфигураций; в обучении и few-shot не участвуют"),
    ]
    add_table(doc, ["Набор", "Файл", "N", "Как получен", "Назначение"], rows,
              widths=[1.5, 2.8, 1.0, 7.2, 4.9], font_size=8.0, first_col_bold=True)
    p(doc, f"Hard-примеры ручного теста (11 из 50): {hard_ids}.", size=9, color="595959")

    h(doc, "4.2. Распределения полей: train против ручного теста", 2)
    dist_rows = []
    for field in ("category", "priority", "sentiment", "product"):
        dist_rows.append(
            (field, distribution_text(data.train_rows, field), distribution_text(data.test_rows, field))
        )
    for field, title in (("order_id", "order_id = null"), ("wants_refund", "wants_refund = true")):
        if field == "order_id":
            tr = sum(1 for r in data.train_rows if r["label"].get("order_id") is None)
            te = sum(1 for r in data.test_rows if r["label"].get("order_id") is None)
        else:
            tr = sum(1 for r in data.train_rows if r["label"].get("wants_refund") is True)
            te = sum(1 for r in data.test_rows if r["label"].get("wants_refund") is True)
        dist_rows.append((title, f"{tr} из {len(data.train_rows)}", f"{te} из {len(data.test_rows)}"))
    add_table(doc, ["Поле", "Train (1600)", "Ручной тест (50)"], dist_rows,
              widths=[2.5, 8.3, 6.6], font_size=7.7, first_col_bold=True)
    p(
        doc,
        "Вывод: train сбалансирован по категориям и приоритетам, но ручной тест намеренно смещён к трудным "
        "случаям — выше доля критических приоритетов (10% против 7,25%), отрицаний и вопросов о возврате, "
        "телефонных дистракторов, падежей и длинных многотемных обращений. Поэтому качество на тесте честнее "
        "отражает реальную эксплуатацию, чем качество на синтетической валидации.",
        size=9.6,
    )

    h(doc, "4.3. Формат промпта и длины в токенах", 2)
    p(
        doc,
        "Промпт zero-shot: компактная русская инструкция (≈465 токенов) + текст обращения + маркер "
        "«Ответ (JSON):\\n{\"category\":». Few-shot добавляет после инструкции 4 фиксированных примера с полными "
        "эталонными JSON (они не пересекаются с eval/test.jsonl). Обучение использует тот же zero-shot префикс, "
        "а целевой completion — хвост канонического JSON после {\"category\". Это гарантирует одинаковый формат "
        "на обучении и инференсе и фиксированный порядок ключей.",
    )
    if data.token_lengths:
        trows = []
        for row in data.token_lengths:
            trows.append(
                (
                    row["split"],
                    row["kind"],
                    row["n"],
                    row["mean"],
                    row["p50"],
                    row["p95"],
                    row["max"],
                    row["over_704"],
                    row["over_800"],
                )
            )
        add_table(
            doc,
            ["Split", "Что измерено", "N", "Среднее", "p50", "p95", "max", "> 704", "> 800"],
            trows,
            widths=[1.5, 4.2, 1.1, 1.6, 1.3, 1.3, 1.3, 1.2, 1.2],
            font_size=8.0,
            first_col_bold=True,
            align_right_from=2,
        )
        tr = data.token_row("train", "prompt + completion")
        te_zero = data.token_row("test", "промпт (zero-shot)")
        te_few = data.token_row("test", "промпт (few-shot)")
        te_comp = data.token_row("test", "completion (ответ)")
        add_quote(
            doc,
            f"train prompt+completion: max {tr.get('max')} токенов (среднее {tr.get('mean')}); "
            f"при max_length=704 не помещалось бы {tr.get('over_704')} из 1600 примеров. "
            f"Тест: zero-shot max {te_zero.get('max')}, few-shot max {te_few.get('max')}; "
            f"эталонный completion на тесте занимает максимум {te_comp.get('max')} токенов.",
            label="Факт из scripts/check_token_lengths.py и notebooks/01_dataset.ipynb",
        )
    bullets(
        doc,
        [
            ("Почему max_length=800, а не 704. ", "При completion_only_loss=True примеры, у которых промпт длиннее лимита, полностью маскируются и отбрасываются TRL, а у остальных длинных примеров обрезается хвост ответа. 704 токена не покрывали часть train, поэтому лимит поднят до 800 — это покрывает 100% пар prompt+completion (максимум 775 токенов)."),
            ("Почему max_new_tokens=96. ", "Эталонный JSON-хвост после {\"category\": занимает до ~60 токенов, поэтому 96 токенов достаточно с запасом на случай многословия модели; ограничение защищает от «бесконечной» генерации."),
            ("Контекст llama-server 4096. ", "Few-shot промпт на тесте занимает до ~1144 токенов; вместе с 96 новыми токенами это с большим запасом меньше 4096, при этом KV-кэш остаётся компактным."),
            ("Кэш префикса. ", "cache_prompt=true позволяет llama.cpp переиспользовать общий префикс (инструкция и few-shot) между запросами, ускоряя серию eval-запросов."),
        ],
    )


def build_training(doc: Any, data: ReportData) -> None:
    """Раздел 5. Обучение LoRA."""
    h(doc, "5. Обучение LoRA-адаптера", 1)
    ts = data.train_summary
    if not ts:
        p(doc, "Артефакты обучения не найдены (artifacts/lora_adapter/train_summary.json).", italic=True)
        return

    h(doc, "5.1. Конфигурация обучения", 2)
    config_rows = [
        ("Базовая модель", "Qwen/Qwen3-0.6B-Base (локально C:/Users/kkost/models/Qwen3-0.6B-Base)"),
        ("Метод", "LoRA (PEFT) + TRL SFTTrainer / SFTConfig"),
        ("LoRA", f"r={ts.get('lora_r')}, alpha={ts.get('lora_alpha')}, dropout=0.05; target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"),
        ("Формат SFT", "completion_only_loss=True, packing=False; example = prompt (target_prefix) + completion (expected_completion)"),
        ("Эпохи / шаги", f"{ts.get('epochs')} эпоха, {ts.get('train_steps_total')} шагов оптимизации"),
        ("Батч", f"per-device {ts.get('batch_size')} × grad accumulation {ts.get('grad_accum')} = эффективный {int(ts.get('batch_size', 1)) * int(ts.get('grad_accum', 4))}"),
        ("Оптимизация", f"AdamW, lr={ts.get('learning_rate')}, cosine scheduler, warmup_steps=10, weight_decay=0.01, seed=42"),
        ("Точность и память", f"{ts.get('dtype')}, gradient_checkpointing={ts.get('gradient_checkpointing')}, attn_implementation=sdpa; USE_HUB_KERNELS=0"),
        ("max_length", f"{ts.get('max_length')} (train max={ts.get('train_max_tokens')}, val max={ts.get('val_max_tokens')} токенов)"),
        ("Данные", f"train={ts.get('train_examples')}, val={ts.get('val_examples')}"),
    ]
    add_table(doc, ["Параметр", "Значение"], config_rows, widths=[3.5, 13.9], font_size=8.4, first_col_bold=True)
    p(
        doc,
        "Почему FP32 и gradient checkpointing: на связке PyTorch 2.11+cu128 / CUDA 12.8 и GTX 1660 Ti (6 ГБ) "
        "FP16-матмул оказался примерно в 7 раз медленнее FP32, поэтому обучение идёт в FP32. В FP32 модель с "
        "эффективным батчем 4 не помещается в 6 ГБ без gradient checkpointing — он включён до оборачивания в PEFT. "
        "Переменная USE_HUB_KERNELS=0 отключает попытку transformers подгрузить liger-kernels/triton из Hub.",
        size=9.5,
    )

    h(doc, "5.2. Фактические результаты обучения", 2)
    result_rows = [
        ("Время обучения", f"{ts.get('train_runtime_sec', 0):.1f} с ({ts.get('train_runtime_sec', 0) / 60:.1f} мин)"),
        ("Скорость", f"{ts.get('train_samples_per_second')} примеров/с"),
        ("Обучаемые параметры", f"{ts.get('trainable_params', 0):,} из {ts.get('total_params', 0):,} ({100 * ts.get('trainable_params', 0) / max(1, ts.get('total_params', 1)):.3f}%)"),
        ("Финальный train loss (сглаженный)", str(ts.get("final_train_loss"))),
        ("Валидационный loss", str(ts.get("final_eval_loss"))),
        ("Точность токенов ответа на val", str(ts.get("final_eval_token_accuracy"))),
        ("Пик выделенной CUDA-памяти", f"{ts.get('peak_cuda_allocated_mib')} МиБ" if ts.get("peak_cuda_allocated_mib") is not None else "—"),
        ("MLflow run", str(ts.get("mlflow_run_id") or "—")),
    ]
    add_table(doc, ["Метрика", "Значение"], result_rows, widths=[5.6, 11.8], font_size=8.6, first_col_bold=True)

    train_entries = [x for x in data.train_log if "loss" in x and x.get("step") is not None]
    eval_entries = [x for x in data.train_log if "eval_loss" in x and x.get("step") is not None]

    def _entries_word(count: int) -> str:
        """Согласует слово «запись» с числом записей в журнале обучения."""
        if count % 10 == 1 and count % 100 != 11:
            return "запись"
        if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
            return "записи"
        return "записей"

    if train_entries:
        head_loss = sum(float(x["loss"]) for x in train_entries[:5]) / min(5, len(train_entries))
        tail_loss = sum(float(x["loss"]) for x in train_entries[-5:]) / min(5, len(train_entries))
        first_step = train_entries[0].get("step")
        last_step = train_entries[-1].get("step")
        p(
            doc,
            f"В train_log_history.json {len(train_entries)} {_entries_word(len(train_entries))} train loss "
            f"(каждые 20 шагов, шаги {first_step}…{last_step}) и {len(eval_entries)} "
            f"{_entries_word(len(eval_entries))} валидации. Сглаженный loss снижается: "
            f"среднее по первым 5 записям {head_loss:.4f} → по последним 5 записям {tail_loss:.4f}.",
            size=9.8,
        )
    if eval_entries:
        ev_rows = []
        for e in eval_entries:
            ev_rows.append(
                (
                    e.get("step"),
                    e.get("epoch"),
                    e.get("eval_loss"),
                    e.get("eval_mean_token_accuracy"),
                    e.get("eval_runtime"),
                    e.get("eval_samples_per_second"),
                )
            )
        add_table(
            doc,
            ["Шаг", "Эпоха", "eval_loss", "eval token accuracy", "eval_runtime, с", "примеров/с"],
            ev_rows,
            widths=[1.4, 1.6, 2.3, 3.8, 3.4, 3.2],
            font_size=8.4,
            align_right_from=0,
        )
    add_image(doc, ADAPTER_DIR / "training_curve.png", "Рис. 2. Кривая обучения: train loss (каждые 20 шагов) и val loss", 15.8)

    h(doc, "5.3. Артефакты и конвертация адаптера", 2)
    adapter_dir_files = sorted(p.name for p in ADAPTER_DIR.iterdir() if p.is_file()) if ADAPTER_DIR.exists() else []
    file_rows = []
    for name in adapter_dir_files:
        fpath = ADAPTER_DIR / name
        file_rows.append((f"artifacts/lora_adapter/{name}", f"{fpath.stat().st_size:,}", f"{fpath.stat().st_size / 2**20:.2f}"))
    if data.gguf_mb is not None:
        size = data.gguf_path.stat().st_size
        file_rows.append(("artifacts/lora_adapter.gguf", f"{size:,}", f"{data.gguf_mb:.2f}"))
    if file_rows:
        gguf_note = f" ({data.gguf_mb:.2f} МБ)" if data.gguf_mb is not None else ""
        p(
            doc,
            "Файлы ниже созданы локально после обучения и конвертации. В репозиторий коммитятся только компактные "
            f"артефакты: GGUF-адаптер{gguf_note}, adapter_config.json, train_summary.json, train_log_history.json и "
            "training_curve.png; PEFT-веса adapter_model.safetensors (~40 МБ) и файлы токенизатора (~11 МБ) "
            "исключены .gitignore.",
            size=9.3,
        )
        add_table(doc, ["Файл", "Байт", "МБ"], file_rows, widths=[8.6, 4.4, 4.4], font_size=8.4, align_right_from=1)
    add_code(
        doc,
        "python llama.cpp/convert_lora_to_gguf.py ^\n"
        "  --base C:\\Users\\kkost\\models\\Qwen3-0.6B-Base artifacts/lora_adapter ^\n"
        "  --outfile artifacts/lora_adapter.gguf --outtype f16",
        caption="Конвертация PEFT-адаптера в GGUF (llama.cpp b13565)",
    )
    p(
        doc,
        "В репозиторий коммитится только компактный GGUF-адаптер (artifacts/lora_adapter.gguf) и небольшие "
        "артефакты обучения; веса базовой модели (~639 МБ Q8_0) в репозитории отсутствуют и при первом запуске "
        "скачиваются scripts/download_model.py (докачка через HTTP Range, проверка размера и опционально SHA-256).",
        size=9.5,
    )
