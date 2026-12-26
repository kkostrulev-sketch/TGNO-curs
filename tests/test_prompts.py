"""Тесты сборки промптов и эталонных ответов (``inference.app.prompts``)."""
from __future__ import annotations

import json

from inference.app.prompts import (
    ANSWER_PREFIX,
    FEW_SHOT_EXAMPLES,
    FIELDS,
    INSTRUCTION,
    build_prompt,
    canonical_label_json,
    expected_completion,
    target_prefix,
)

SAMPLE_TEXT = "С меня дважды списали деньги за заказ 318704. Верните лишнее!"
SAMPLE_LABEL = {
    "category": "оплата",
    "priority": "высокий",
    "sentiment": "негативный",
    "order_id": "ORD-318704",
    "product": None,
    "wants_refund": True,
}


def test_instruction_mentions_all_fields_in_order() -> None:
    positions = [INSTRUCTION.index(field) for field in FIELDS]
    assert positions == sorted(positions)


def test_prompt_keys_order() -> None:
    assert FIELDS == (
        "category",
        "priority",
        "sentiment",
        "order_id",
        "product",
        "wants_refund",
    )


def test_few_shot_has_four_examples() -> None:
    assert len(FEW_SHOT_EXAMPLES) == 4


def test_canonical_label_json_key_order() -> None:
    shuffled = {
        "wants_refund": True,
        "product": None,
        "order_id": "ORD-318704",
        "sentiment": "негативный",
        "priority": "высокий",
        "category": "оплата",
    }
    rendered = canonical_label_json(shuffled)
    assert rendered == json.dumps(SAMPLE_LABEL, ensure_ascii=False, separators=(", ", ": "))
    assert list(json.loads(rendered)) == list(FIELDS)


def test_expected_completion_uses_prefix() -> None:
    completion = expected_completion(SAMPLE_LABEL)
    assert completion.startswith(' "оплата"')
    assert json.loads(ANSWER_PREFIX + completion) == SAMPLE_LABEL


def test_zero_shot_prompt_contains_text_and_prefix() -> None:
    prompt = build_prompt(SAMPLE_TEXT, "zero")
    assert INSTRUCTION in prompt
    assert SAMPLE_TEXT in prompt
    assert prompt.endswith(ANSWER_PREFIX)
    # В few-shot инструкция не должна содержать готовый JSON-пример.
    assert '{"category":' not in INSTRUCTION
    assert prompt.count("Обращение:") == 1


def test_few_shot_prompt_contains_examples_and_is_longer() -> None:
    zero = build_prompt(SAMPLE_TEXT, "zero")
    few = build_prompt(SAMPLE_TEXT, "few")
    assert len(few) > len(zero)
    assert few.count("Обращение:") == len(FEW_SHOT_EXAMPLES) + 1
    for example in FEW_SHOT_EXAMPLES:
        assert example["text"] in few
        assert canonical_label_json(example["label"]) in few
    assert few.endswith(ANSWER_PREFIX)
    assert SAMPLE_TEXT in few


def test_prompt_strips_whitespace_from_text() -> None:
    assert build_prompt("  текст обращения  ", "zero") == build_prompt("текст обращения", "zero")


def test_target_prefix_equals_zero_prompt_start() -> None:
    prefix = target_prefix(SAMPLE_TEXT)
    assert build_prompt(SAMPLE_TEXT, "zero").startswith(prefix)
    assert prefix.endswith(ANSWER_PREFIX)
