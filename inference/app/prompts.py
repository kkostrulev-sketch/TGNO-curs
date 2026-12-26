"""Промпты, допустимые значения полей и сборка few-shot примеров.

Модуль не зависит от FastAPI и используется одновременно сервисом инференса,
скриптом обучения и скриптом оценки — это гарантирует одинаковый формат
промпта во всех экспериментах.
"""
from __future__ import annotations

import json
from typing import Any, Final, Literal

PromptMode = Literal["zero", "few"]

FIELDS: Final[tuple[str, ...]] = (
    "category",
    "priority",
    "sentiment",
    "order_id",
    "product",
    "wants_refund",
)
CATEGORIES: Final[tuple[str, ...]] = (
    "оплата",
    "доставка",
    "возврат",
    "техническая_поддержка",
    "аккаунт",
)
PRIORITIES: Final[tuple[str, ...]] = ("низкий", "средний", "высокий", "критический")
SENTIMENTS: Final[tuple[str, ...]] = ("негативный", "нейтральный", "позитивный")
PRODUCTS: Final[tuple[str, ...]] = (
    "смартфон",
    "ноутбук",
    "наушники",
    "умные_часы",
    "планшет",
    "телевизор",
)

# Префикс ответа: модель продолжает строку с уже открытым JSON-объектом.
# Это убирает вариативность вступления и гарантирует наличие ключа category.
ANSWER_PREFIX: Final[str] = '{"category":'

INSTRUCTION: Final[str] = """Разбери обращение в поддержку магазина электроники и верни один JSON-объект с ключами category, priority, sentiment, order_id, product, wants_refund.
category — главная цель: оплата (платёж, списание, рассрочка, скидка, чек), доставка (сроки, статус, адрес, курьер, упаковка), возврат (возврат или обмен товара, деньги за товар, брак, пересорт), техническая_поддержка (поломка, настройка, прошивка, комплектация, ремонт, гарантия, безопасность), аккаунт (вход, пароль, блокировка, данные, бонусы).
priority: низкий (вопрос, благодарность), средний (обычная проблема), высокий (двойное списание, потеря денег, блокировка аккаунта, заказ не пришёл, задержка >10 дней, срыв важного срока, задержка возврата денег), критический (угроза безопасности, мошенничество, взлом с кражей денег, угроза полицией, судом, Роспотребнадзором).
sentiment: негативный (жалоба, раздражение, сарказм), нейтральный (факт, вопрос), позитивный (благодарность, похвала).
order_id: "ORD-123456" или null; «заказ 123456», «№ 123456», «#123456»; телефоны, даты, суммы — не заказ.
product: смартфон (телефон), ноутбук, наушники, умные_часы, планшет, телевизор или null, если товар не назван; учитывай падежи.
wants_refund: true при явной просьбе вернуть деньги («верните деньги», «верните оплату», «верните разницу»); обмен, возврат товара, вопрос о возврате, благодарность за деньги — false.
Деньги за товар — category "возврат"; списание или платёж (даже при взломе) — "оплата"; угроза безопасности устройства — "техническая_поддержка". Вежливые слова не делают жалобу позитивной."""

# Few-shot примеры намеренно не пересекаются с eval/test.jsonl.
FEW_SHOT_EXAMPLES: Final[tuple[dict[str, Any], ...]] = (
    {
        "text": (
            "Вчера оформил заказ на ноутбук, а сегодня увидел, что деньги списались "
            "два раза. Верните лишнюю сумму! Заказ № 271845."
        ),
        "label": {
            "category": "оплата",
            "priority": "высокий",
            "sentiment": "негативный",
            "order_id": "ORD-271845",
            "product": "ноутбук",
            "wants_refund": True,
        },
    },
    {
        "text": (
            "Подскажите, можно ли перенести доставку заказа 360912 на субботу? "
            "Мы будем дома только после обеда."
        ),
        "label": {
            "category": "доставка",
            "priority": "низкий",
            "sentiment": "нейтральный",
            "order_id": "ORD-360912",
            "product": None,
            "wants_refund": False,
        },
    },
    {
        "text": (
            "После обновления наушники перестали подключаться к смартфону. "
            "Перезагрузка не помогает. Как это исправить?"
        ),
        "label": {
            "category": "техническая_поддержка",
            "priority": "средний",
            "sentiment": "нейтральный",
            "order_id": None,
            "product": "наушники",
            "wants_refund": False,
        },
    },
    {
        "text": (
            "Хочу поменять почту в личном кабинете, но подтверждение приходит "
            "на старую почту. Как обновить данные?"
        ),
        "label": {
            "category": "аккаунт",
            "priority": "средний",
            "sentiment": "нейтральный",
            "order_id": None,
            "product": None,
            "wants_refund": False,
        },
    },
)


def canonical_label_json(label: dict[str, Any]) -> str:
    """Сериализует эталонную метку в JSON так, как ожидается в промпте.

    Порядок ключей фиксирован, пробелы после разделителей совпадают с
    форматом, который генерирует модель.
    """
    ordered = {field: label[field] for field in FIELDS}
    return json.dumps(ordered, ensure_ascii=False)


def target_prefix(text: str) -> str:
    """Возвращает промпт без few-shot примеров — заканчивается на ``ANSWER_PREFIX``.

    Именно эта строка используется при обучении (без few-shot) и в zero-shot
    инференсе. Completion-часть ответа — ``canonical_label_json(label)[len(ANSWER_PREFIX):]``.
    """
    return f"{INSTRUCTION}\n\nОбращение:\n{text.strip()}\n\nОтвет (JSON):\n{ANSWER_PREFIX}"


def build_prompt(text: str, mode: PromptMode = "zero") -> str:
    """Собирает промпт для инференса в режиме ``zero`` или ``few``.

    В few-shot режиме перед целевым обращением добавляются фиксированные
    примеры из :data:`FEW_SHOT_EXAMPLES`; целевой префикс остаётся тем же,
    что и при обучении.
    """
    if mode not in ("zero", "few"):
        raise ValueError(f"Неизвестный режим промпта: {mode!r}")
    if mode == "zero":
        return target_prefix(text)

    blocks = [INSTRUCTION]
    for idx, example in enumerate(FEW_SHOT_EXAMPLES, start=1):
        blocks.append(
            f"Пример {idx}.\nОбращение:\n{example['text']}\n\n"
            f"Ответ (JSON):\n{canonical_label_json(example['label'])}"
        )
    blocks.append(f"Обращение:\n{text.strip()}\n\nОтвет (JSON):\n{ANSWER_PREFIX}")
    return "\n\n".join(blocks)


def expected_completion(label: dict[str, Any]) -> str:
    """Возвращает completion-часть (без ``{"category":``) для обучения SFT."""
    full = canonical_label_json(label)
    if not full.startswith(ANSWER_PREFIX):
        raise ValueError("Некорректная метка: JSON должен начинаться с category")
    return full[len(ANSWER_PREFIX):]
