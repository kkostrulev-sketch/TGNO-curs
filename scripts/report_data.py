"""Загрузка и расчёт данных для Word-отчёта «НЕ СКИДЫВАТЬ.docx»."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import FIELDS, evaluate_predictions, summarize_errors  # noqa: E402
from storage.metrics import percentile  # noqa: E402

ARTIFACTS = PROJECT_ROOT / "artifacts"
ADAPTER_DIR = ARTIFACTS / "lora_adapter"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
MLFLOW_DIR = PROJECT_ROOT / "mlflow"
MODEL_CANDIDATES = (
    Path(r"C:\Users\kkost\models\Qwen3-0.6B-Base"),
    Path(r"C:\Users\kkost\models\Qwen3-0.6B"),
)
CONFIGS = ("base_zero", "base_few", "lora_zero", "lora_few")
CONFIG_LABELS = {
    "base_zero": "Базовая · zero-shot",
    "base_few": "Базовая · few-shot",
    "lora_zero": "Дообученная · zero-shot",
    "lora_few": "Дообученная · few-shot",
}
DIFFICULTY_ORDER = ("easy", "medium", "hard")


def read_json(path: Path) -> Any:
    """Читает JSON-файл или возвращает None, если его нет."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Читает JSONL-файл."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _length_stats(values: list[int]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 1) if values else 0.0,
        "p50": int(round(percentile([float(v) for v in values], 50))) if values else 0,
        "p95": int(round(percentile([float(v) for v in values], 95))) if values else 0,
        "max": max(values) if values else 0,
        "over_704": sum(1 for v in values if v > 704),
        "over_800": sum(1 for v in values if v > 800),
    }


def compute_token_lengths(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Считает длины промптов и ответов токенизатором Qwen3 (если модель доступна)."""
    from inference.app.prompts import build_prompt, expected_completion, target_prefix

    tokenizer = None
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(str(candidate))
                break
            except Exception as exc:  # pragma: no cover
                print(f"[warn] токенизатор не загружен из {candidate}: {exc}", flush=True)
    if tokenizer is None:
        return []

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    out: list[dict[str, Any]] = []
    for split in ("train", "val"):
        data = rows[split]
        full = [n_tokens(target_prefix(r["text"]) + expected_completion(r["label"])) for r in data]
        comp = [n_tokens(expected_completion(r["label"])) for r in data]
        stats = _length_stats(full)
        out.append({"split": split, "kind": "prompt + completion", **stats, "comp_max": max(comp)})
    test = rows["test"]
    for mode in ("zero", "few"):
        lens = [n_tokens(build_prompt(r["text"], mode)) for r in test]
        stats = _length_stats(lens)
        out.append({"split": "test", "kind": f"промпт ({mode}-shot)", **stats, "comp_max": None})
    comp_test = [n_tokens(expected_completion(r["label"])) for r in test]
    out.append(
        {
            "split": "test",
            "kind": "completion (ответ)",
            **_length_stats(comp_test),
            "over_704": 0,
            "over_800": 0,
            "comp_max": max(comp_test),
        }
    )
    return out


@dataclass
class ReportData:
    """Все данные, необходимые для сборки отчёта."""

    train_rows: list[dict[str, Any]] = field(default_factory=list)
    val_rows: list[dict[str, Any]] = field(default_factory=list)
    test_rows: list[dict[str, Any]] = field(default_factory=list)
    train_summary: dict[str, Any] = field(default_factory=dict)
    train_log: list[dict[str, Any]] = field(default_factory=list)
    eval_payload: dict[str, Any] = field(default_factory=dict)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    preds: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    difficulty: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    mlflow_runs: list[dict[str, Any]] = field(default_factory=list)
    demo: dict[str, Any] | None = None
    token_lengths: list[dict[str, Any]] = field(default_factory=list)
    gguf_mb: float | None = None
    gguf_path: Path = field(default_factory=Path)
    tests_total: int = 131

    @property
    def best(self) -> str:
        return max(self.metrics, key=lambda c: self.metrics[c]["micro_f1"])

    def token_row(self, split: str, kind: str) -> dict[str, Any]:
        for row in self.token_lengths:
            if row["split"] == split and row["kind"] == kind:
                return row
        return {}

    def errors(self, cfg: str) -> list[dict[str, Any]]:
        rows = [{**r, "label": r["gold"]} for r in self.preds.get(cfg, [])]
        return summarize_errors(rows)

    def gold_errors(self, cfg: str) -> list[dict[str, Any]]:
        """Ошибки с полными полями (id, текст, note, diffs)."""
        pred_rows = {r["id"]: r for r in self.preds.get(cfg, [])}
        result: list[dict[str, Any]] = []
        for err in self.errors(cfg):
            row = pred_rows.get(err["id"], {})
            result.append({**err, "difficulty": row.get("difficulty"), "note": row.get("note"), "text": row.get("text", "")})
        return result


def load_report_data() -> ReportData:
    """Загружает все реальные артефакты проекта."""
    data = ReportData()
    data.train_rows = read_jsonl(PROJECT_ROOT / "data" / "train.jsonl")
    data.val_rows = read_jsonl(PROJECT_ROOT / "data" / "val.jsonl")
    data.test_rows = read_jsonl(PROJECT_ROOT / "eval" / "test.jsonl")
    data.train_summary = read_json(ADAPTER_DIR / "train_summary.json") or {}
    data.train_log = read_json(ADAPTER_DIR / "train_log_history.json") or []

    payload = read_json(RESULTS_DIR / "eval_results.json") or {}
    data.eval_payload = payload
    for item in payload.get("configs", []):
        data.results[item["config"]] = item
    for cfg in data.results:
        data.metrics[cfg] = data.results[cfg]["metrics"]
        data.preds[cfg] = read_jsonl(RESULTS_DIR / f"predictions_{cfg}.jsonl")
        rows = [{**r, "label": r["gold"]} for r in data.preds[cfg]]
        data.difficulty[cfg] = {"all": evaluate_predictions(rows)}
        for diff in DIFFICULTY_ORDER:
            subset = [r for r in rows if r.get("difficulty") == diff]
            if subset:
                data.difficulty[cfg][diff] = evaluate_predictions(subset)

    mlflow_export = read_json(MLFLOW_DIR / "experiments.json") or {}
    data.mlflow_runs = mlflow_export.get("runs", [])
    data.demo = read_json(PROJECT_ROOT / "data" / "runtime" / "demo_results.json")
    data.token_lengths = compute_token_lengths(
        {"train": data.train_rows, "val": data.val_rows, "test": data.test_rows}
    )
    gguf = ARTIFACTS / "lora_adapter.gguf"
    data.gguf_path = gguf
    if gguf.exists():
        data.gguf_mb = round(gguf.stat().st_size / 2**20, 2)
    counter = PROJECT_ROOT / "data" / "runtime" / "pytest_total.txt"
    if counter.exists():
        try:
            data.tests_total = int(counter.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return data


def _fmt_num(value: Any, digits: int = 3, dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def distribution_text(rows: list[dict[str, Any]], field_name: str) -> str:
    """Строка «значение: n» для распределения поля."""
    counts: dict[str, int] = {}
    for row in rows:
        value = row["label"].get(field_name)
        key = "null" if value is None else str(value)
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{k} — {v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
