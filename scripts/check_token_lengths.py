"""Быстрая проверка длин промптов/ответов в токенах токенизатором Qwen3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer  # noqa: E402

from inference.app.prompts import build_prompt, expected_completion, target_prefix  # noqa: E402

MODEL_DIR = r"C:\Users\kkost\models\Qwen3-0.6B-Base"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def n_tokens(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    for rel in ("data/train.jsonl", "data/val.jsonl"):
        data = rows(ROOT / rel)
        full = [n_tokens(tok, target_prefix(r["text"]) + expected_completion(r["label"])) for r in data]
        prompt = [n_tokens(tok, target_prefix(r["text"])) for r in data]
        comp = [n_tokens(tok, expected_completion(r["label"])) for r in data]
        ordered = sorted(full)
        print(
            rel, "n", len(data), "max", max(full), "p50", ordered[len(ordered) // 2],
            "p95", ordered[int(0.95 * len(ordered))], "over704", sum(x > 704 for x in full),
            "prompt_max", max(prompt), "comp_max", max(comp), "sum_max", max(prompt) + max(comp),
        )
    test = rows(ROOT / "eval/test.jsonl")
    for mode in ("zero", "few"):
        lens = [n_tokens(tok, build_prompt(r["text"], mode)) for r in test]
        print("test", mode, "max", max(lens), "mean", round(sum(lens) / len(lens), 1))
    comp_test = [n_tokens(tok, expected_completion(r["label"])) for r in test]
    print("test comp max", max(comp_test))


if __name__ == "__main__":
    main()
