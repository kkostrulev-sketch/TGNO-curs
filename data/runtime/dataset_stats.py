"""Печатает сводные распределения датасетов для README/Word."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Users\kkost\tgo-support-extractor")
FIELDS = ("category", "priority", "sentiment", "product")


def load(rel: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / rel).read_text(encoding="utf-8").splitlines() if line.strip()]


for rel in ("data/train.jsonl", "data/val.jsonl", "eval/test.jsonl"):
    rows = load(rel)
    print(f"== {rel} n={len(rows)}")
    for field in FIELDS:
        c = Counter(str(r["label"][field]) for r in rows)
        print(" ", field, dict(c.most_common()))
    print("  null order_id:", sum(1 for r in rows if r["label"]["order_id"] is None),
          "| wants_refund true:", sum(1 for r in rows if r["label"]["wants_refund"] is True))
    if "difficulty" in rows[0]:
        print("  difficulty:", dict(Counter(r["difficulty"] for r in rows)))
    text_len = [len(r["text"]) for r in rows]
    print("  chars text: mean", round(sum(text_len) / len(text_len), 1), "max", max(text_len))
