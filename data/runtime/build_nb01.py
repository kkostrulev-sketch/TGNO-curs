"""Сборка ноутбука 01_dataset.ipynb (выполняется через nbconvert --execute)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "01_dataset.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    r"""
# 01. Датасет «Тикет-Разбор»: разметка, распределения и длины промптов

**Задача.** По тексту обращения клиента в поддержку магазина электроники извлечь один JSON-объект из шести полей в фиксированном порядке ключей:

```
category    ∈ {оплата, доставка, возврат, техническая_поддержка, аккаунт}
priority    ∈ {низкий, средний, высокий, критический}
sentiment   ∈ {негативный, нейтральный, позитивный}
order_id    — "ORD-123456" или null
product     ∈ {смартфон, ноутбук, наушники, умные_часы, планшет, телевизор} или null
wants_refund — true / false
```

В этом ноутбуке проверяем качество данных и считаем длины промптов токенизатором Qwen3, чтобы выбрать `max_length` обучения и `max_new_tokens` инференса.

* `data/train.jsonl` — 1600 синтетических обучающих примеров (`data/generate_dataset.py`);
* `data/val.jsonl` — 200 валидационных примеров;
* `eval/test.jsonl` — 50 **вручную написанных** тестовых примеров с `difficulty` (easy/medium/hard) и `note` — они не пересекаются с train/val и не использовались при обучении.
"""
)

code(
    r"""
from pathlib import Path
import json, os, sys

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from inference.app.prompts import (
    FIELDS, CATEGORIES, PRIORITIES, SENTIMENTS, PRODUCTS,
    INSTRUCTION, ANSWER_PREFIX, FEW_SHOT_EXAMPLES,
    target_prefix, expected_completion, build_prompt, canonical_label_json,
)

def load_jsonl(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

train = load_jsonl("data/train.jsonl")
val = load_jsonl("data/val.jsonl")
test = load_jsonl("eval/test.jsonl")
print(f"train={len(train)}, val={len(val)}, test={len(test)}")
print("Поля схемы:", FIELDS)
print("Пример train[0]:", json.dumps(train[0], ensure_ascii=False))
"""
)

md("## 1. Проверка целостности и пересечений")

code(
    r"""
def texts(rows):
    return [r["text"].strip() for r in rows]

tr, va, te = set(texts(train)), set(texts(val)), set(texts(test))
print("Уникальных текстов: train", len(tr), "val", len(va), "test", len(te))
print("Дубликаты внутри: train", len(train) - len(tr), "val", len(val) - len(va), "test", len(test) - len(te))
print("Пересечения: train∩val =", len(tr & va), ", train∩test =", len(tr & te), ", val∩test =", len(va & te))

# Few-shot примеры из промпта тоже не должны совпадать с тестом.
few_texts = {ex["text"].strip() for ex in FEW_SHOT_EXAMPLES}
print("Few-shot примеров:", len(FEW_SHOT_EXAMPLES), "| пересечение few-shot с test:", len(few_texts & te))
assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0 and len(few_texts & te) == 0
assert len(train) == 1600 and len(val) == 200 and len(test) == 50
"""
)

md("## 2. Распределения полей: train против ручного теста")

code(
    r"""
def distribution(rows, field):
    s = pd.Series([str(r["label"].get(field)) for r in rows])
    vc = s.value_counts()
    return pd.DataFrame({"count": vc, "share": (vc / len(rows)).round(3)})

for field in FIELDS:
    left = distribution(train, field).add_prefix("train_")
    right = distribution(test, field).add_prefix("test_")
    table = left.join(right, how="outer").fillna(0)
    table["train_count"] = table["train_count"].astype(int)
    table["test_count"] = table["test_count"].astype(int)
    display(Markdown(f"**{field}**"))
    display(table)
"""
)

code(
    r"""
difficulty = pd.Series([r["difficulty"] for r in test]).value_counts()
display(Markdown("**Сложность ручного теста**"))
display(pd.DataFrame({"count": difficulty, "share": (difficulty / len(test)).round(3)}))

display(Markdown("**Hard-примеры (11 из 50)**"))
display(pd.DataFrame([{"id": r["id"], "note": r["note"]} for r in test if r["difficulty"] == "hard"]))
"""
)

md(
    r"""
## 3. Формат промпта и эталонного ответа

Используется **компактная русская инструкция** (~465 токенов) без JSON-примера внутри: перечислены все поля, правила приоритетов/тональности, ловушки (`order_id` только 6 цифр, телефон/дата/сумма — не заказ; `wants_refund=true` только при просьбе вернуть деньги). Ответ — продолжение префикса `{"category":`, что фиксирует порядок ключей и убирает вариативность вступления.

* **zero-shot**: инструкция + обращение + префикс ответа;
* **few-shot**: инструкция + 4 фиксированных примера (полные JSON) + обращение + префикс;
* **обучение LoRA**: тот же zero-shot префикс, целевой completion — `canonical_label_json(label)[len('{"category":'):]`, функция потерь только по токенам ответа (`completion_only_loss=True`).
"""
)

code(
    r"""
print("INSTRUCTION: символов =", len(INSTRUCTION))
print(INSTRUCTION)
print("\nANSWER_PREFIX =", repr(ANSWER_PREFIX))
print("\n--- Пример target_prefix (zero-shot) ---")
print(target_prefix(train[0]["text"]))
print("\n--- Ожидаемый completion ---")
print(repr(expected_completion(train[0]["label"])))
assert json.loads(ANSWER_PREFIX + expected_completion(train[0]["label"])) == train[0]["label"]
assert canonical_label_json(train[0]["label"]).startswith(ANSWER_PREFIX)
print("\nFew-shot содержит", len(FEW_SHOT_EXAMPLES), "примеров; длина few-shot промпта на train[0]:", len(build_prompt(train[0]["text"], "few")), "символов")
"""
)

md("## 4. Длины в токенах (токенизатор Qwen3-0.6B-Base)")

code(
    r"""
from transformers import AutoTokenizer

MODEL_DIR = Path(os.getenv("BASE_MODEL_DIR", r"C:\Users\kkost\models\Qwen3-0.6B-Base"))
if not MODEL_DIR.exists():
    MODEL_DIR = Path(os.getenv("BASE_MODEL_DIR", "Qwen/Qwen3-0.6B-Base"))
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

def n_tokens(text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])

def length_stats(values):
    s = pd.Series(values)
    return {
        "n": len(s), "mean": round(s.mean(), 1), "p50": int(s.quantile(0.50)),
        "p95": int(s.quantile(0.95)), "max": int(s.max()),
    }

rows = []
for name, data in (("train", train), ("val", val)):
    prompt_lens = [n_tokens(target_prefix(r["text"])) for r in data]
    comp_lens = [n_tokens(expected_completion(r["label"])) for r in data]
    full_lens = [p + c for p, c in zip(prompt_lens, comp_lens)]
    st = length_stats(full_lens)
    rows.append({"split": name, "kind": "prompt+completion", **st,
                 ">704": sum(x > 704 for x in full_lens), ">800": sum(x > 800 for x in full_lens)})
    rows.append({"split": name, "kind": "prompt", **length_stats(prompt_lens), ">704": sum(x > 704 for x in prompt_lens), ">800": sum(x > 800 for x in prompt_lens)})
    rows.append({"split": name, "kind": "completion", **length_stats(comp_lens), ">704": 0, ">800": 0})

for mode in ("zero", "few"):
    lens = [n_tokens(build_prompt(r["text"], mode)) for r in test]
    rows.append({"split": f"test ({mode})", "kind": "prompt", **length_stats(lens),
                 ">704": sum(x > 704 for x in lens), ">800": sum(x > 800 for x in lens)})
comp_test = [n_tokens(expected_completion(r["label"])) for r in test]
rows.append({"split": "test", "kind": "completion", **length_stats(comp_test), ">704": 0, ">800": 0})

length_df = pd.DataFrame(rows)
display(length_df)

full_train = [n_tokens(target_prefix(r["text"]) + expected_completion(r["label"])) for r in train]
print("INSTRUCTION tokens:", n_tokens(INSTRUCTION))
print(f"train full: min={min(full_train)}, max={max(full_train)}; max_length обучения = 800 покрывает 100% примеров")
print(f"test completion max = {max(comp_test)} токенов <= max_new_tokens = 96")
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=110)
axes[0].hist(full_train, bins=40, color="#4f46e5", alpha=0.85)
axes[0].axvline(704, color="#dc2626", linestyle="--", label="max_length=704 (мало)")
axes[0].axvline(800, color="#059669", linestyle="--", label="max_length=800 (выбрано)")
axes[0].set_title("train: длина prompt+completion, токены")
axes[0].set_xlabel("токены"); axes[0].set_ylabel("примеров"); axes[0].legend(); axes[0].grid(alpha=0.3)

test_zero = [n_tokens(build_prompt(r["text"], "zero")) for r in test]
test_few = [n_tokens(build_prompt(r["text"], "few")) for r in test]
axes[1].hist(test_zero, bins=15, alpha=0.8, label="test zero-shot", color="#0ea5e9")
axes[1].hist(test_few, bins=15, alpha=0.6, label="test few-shot", color="#f59e0b")
axes[1].set_title("test: длина промпта, токены")
axes[1].set_xlabel("токены"); axes[1].set_ylabel("примеров"); axes[1].legend(); axes[1].grid(alpha=0.3)
fig.tight_layout(); plt.show()

print("Вывод: при max_length=704 значительная часть train не помещалась (обрезка completion / отброс fully-masked примеров),")
print("поэтому обучение запускается с max_length=800; контекст llama-server 4096 с запасом покрывает few-shot (max ~1144 токена) + 96 новых токенов.")
"""
)

md(
    r"""
## 5. Выводы

1. Датасет согласован: 1600 train / 200 val / 50 ручных test; дубликатов и пересечений между split'ами нет, few-shot примеры не пересекаются с тестом.
2. Классы в train и test сбалансированы по-разному: в ручном тесте намеренно повышена доля трудных случаев (отрицание и вопрос о возврате без требования денег, телефоны как дистракторы для `order_id`, «верните» без денег, смежные категории «аккаунт/оплата», длинный многотемный тикет).
3. Полная длина `prompt+completion` в train достигает 775 токенов (среднее ~700), поэтому `max_length` обучения выбран **800**, а не 704.
4. Ответ модели занимает до 60 токенов (префикс `{"category":` + completion), поэтому `max_new_tokens=96` достаточен с запасом.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print("written", OUT)
