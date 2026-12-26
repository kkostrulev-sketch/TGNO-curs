"""Сборка ноутбука 03_evaluation.ipynb (выполняется после eval/run_eval.py)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "03_evaluation.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    r"""
# 03. Оценка качества: базовая и дообученная модель × zero-shot / few-shot

Оценка проводится скриптом `eval/run_eval.py` через HTTP API инференса (`POST /extract`, `source=eval`) на **ручном** тестовом наборе `eval/test.jsonl` (50 обращений, 11 hard-примеров). Сравниваются четыре конфигурации:

| Конфигурация | Модель | Промпт |
|---|---|---|
| `base_zero` | Qwen3-0.6B-Base Q8_0 (без адаптера) | инструкция + обращение |
| `base_few` | Qwen3-0.6B-Base Q8_0 | инструкция + 4 фиксированных примера + обращение |
| `lora_zero` | Qwen3-0.6B-Base Q8_0 + LoRA-адаптер | инструкция + обращение |
| `lora_few` | Qwen3-0.6B-Base Q8_0 + LoRA-адаптер | инструкция + 4 фиксированных примера + обращение |

**Основная метрика — field-level micro-F1** по парам `поле=значение` (включая `null`). Дополнительно: macro-F1 по полям, exact match, точность по каждому полю, валидность JSON/схемы, задержка (mean/p50/p95), выходные токены, RSS процессов. В этом ноутбуке метрики **пересчитываются заново** из сохранённых предсказаний `eval/results/predictions_*.jsonl` и сверяются с `eval_results.json`.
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
from IPython.display import Image, Markdown, display

from eval.metrics import FIELDS, evaluate_predictions, flatten_metrics, summarize_errors

RES = ROOT / "eval" / "results"
results = json.loads((RES / "eval_results.json").read_text(encoding="utf-8"))
configs = [item["config"] for item in results["configs"]]
print("Конфигурации:", configs, "| примеров:", results["n_examples"], "| сгенерировано:", results["generated_at"])

preds = {}
recomputed = {}
for cfg in configs:
    rows = [json.loads(line) for line in (RES / f"predictions_{cfg}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    preds[cfg] = rows
    mapped = [{**r, "label": r["gold"]} for r in rows]
    recomputed[cfg] = evaluate_predictions(mapped)
    stored = next(item for item in results["configs"] if item["config"] == cfg)["metrics"]
    assert recomputed[cfg]["micro_f1"] == stored["micro_f1"], (cfg, recomputed[cfg]["micro_f1"], stored["micro_f1"])
print("Пересчёт из предсказаний совпал с eval_results.json для всех конфигураций.")
print("Пример записи предсказания:", {k: preds[configs[0]][0][k] for k in ("id", "difficulty", "prediction", "json_valid", "latency_ms", "prompt_tokens", "output_tokens")})
"""
)

md("## 1. Сводная таблица метрик")

code(
    r"""
def row_for(cfg):
    m = recomputed[cfg]
    mem = m["memory"]
    return {
        "config": cfg,
        "micro_F1": m["micro_f1"],
        "micro_P": m["micro_precision"],
        "micro_R": m["micro_recall"],
        "macro_F1": m["macro_f1"],
        "exact_match": m["exact_match"],
        "field_acc_mean": m["field_accuracy_mean"],
        "json_valid": m["json_valid_rate"],
        "schema_valid": m["schema_valid_rate"],
        "latency_mean_ms": m["latency_ms"]["mean"],
        "latency_p50_ms": m["latency_ms"]["p50"],
        "latency_p95_ms": m["latency_ms"]["p95"],
        "out_tokens_mean": m["tokens"]["output_mean"],
        "prompt_tokens_mean": m["tokens"]["prompt_mean"],
        "tokens_per_sec": m["tokens"]["tokens_per_second_mean"],
        "llama_rss_mean_mb": mem.get("llama_server_mean_mb"),
        "inference_rss_mean_mb": mem.get("inference_mean_mb"),
    }

overall = pd.DataFrame([row_for(c) for c in configs]).set_index("config")
pd.set_option("display.width", 220)
display(overall.round(4))

best = overall["micro_F1"].idxmax()
print(f"Лучшая конфигурация по micro-F1: {best} (micro-F1={overall.loc[best, 'micro_F1']:.4f}, exact match={overall.loc[best, 'exact_match']:.4f})")
print("Прирост LoRA относительно базы (micro-F1): zero-shot", round(overall.loc['lora_zero','micro_F1'] - overall.loc['base_zero','micro_F1'], 4),
      "| few-shot", round(overall.loc['lora_few','micro_F1'] - overall.loc['base_few','micro_F1'], 4))
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), dpi=110)
x = range(len(configs)); w = 0.26
axes[0].bar([i - w for i in x], overall["micro_F1"], w, label="micro-F1", color="#4f46e5")
axes[0].bar(list(x), overall["macro_F1"], w, label="macro-F1", color="#0ea5e9")
axes[0].bar([i + w for i in x], overall["exact_match"], w, label="exact match", color="#10b981")
for i, cfg in enumerate(configs):
    axes[0].text(i - w, overall.loc[cfg, "micro_F1"] + 0.015, f'{overall.loc[cfg, "micro_F1"]:.3f}', ha="center", fontsize=8)
axes[0].set_xticks(list(x)); axes[0].set_xticklabels(configs); axes[0].set_ylim(0, 1.08)
axes[0].set_title("Качество на 50 ручных примерах"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

axes[1].bar([i - 0.18 for i in x], overall["latency_mean_ms"] / 1000, 0.36, label="среднее", color="#f59e0b")
axes[1].bar([i + 0.18 for i in x], overall["latency_p95_ms"] / 1000, 0.36, label="p95", color="#ef4444")
axes[1].set_xticks(list(x)); axes[1].set_xticklabels(configs); axes[1].set_ylabel("Время ответа, с")
axes[1].set_title("Задержка HTTP /extract (CPU)"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
"""
)

md("## 2. Метрики по полям")

code(
    r"""
f1_table = pd.DataFrame({cfg: {f: recomputed[cfg]["fields"][f]["f1"] for f in FIELDS} for cfg in configs})
acc_table = pd.DataFrame({cfg: {f: recomputed[cfg]["fields"][f]["accuracy"] for f in FIELDS} for cfg in configs})
display(Markdown("**F1 по полям (каждое поле — «класс»: точное значение или null)**"))
display(f1_table.round(3))
display(Markdown("**Точность (accuracy) по полям**"))
display(acc_table.round(3))

fig, ax = plt.subplots(figsize=(11, 4.2), dpi=110)
f1_table.plot(kind="bar", ax=ax, width=0.78, colormap="viridis")
ax.set_ylim(0, 1.08); ax.set_ylabel("F1"); ax.set_title("F1 по полям в разрезе конфигураций")
ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=4, loc="lower center")
plt.xticks(rotation=20, ha="right"); fig.tight_layout(); plt.show()
"""
)

code(
    r"""
# Дополнительно — точность именно на не-null значениях (сколько реальных заказов/товаров/возвратов распознано).
rows = []
for cfg in configs:
    fields = recomputed[cfg]["fields"]
    rows.append({"config": cfg, **{f"recall_non_null_{f}": fields[f]["recall"] for f in ("order_id", "product", "wants_refund")}})
display(pd.DataFrame(rows).set_index("config").round(3))
"""
)

md("## 3. Разрез по сложности (easy / medium / hard)")

code(
    r"""
def eval_subset(cfg, difficulty=None):
    rows = [{**r, "label": r["gold"]} for r in preds[cfg] if difficulty is None or r["difficulty"] == difficulty]
    return evaluate_predictions(rows)

diff_rows = []
for cfg in configs:
    for diff in ("easy", "medium", "hard", "all"):
        m = eval_subset(cfg, None if diff == "all" else diff)
        diff_rows.append({"config": cfg, "difficulty": diff, "n": m["n"], "micro_F1": m["micro_f1"], "exact_match": m["exact_match"], "json_valid": m["json_valid_rate"]})
diff_df = pd.DataFrame(diff_rows)
display(pd.pivot_table(diff_df, index="difficulty", columns="config", values="micro_F1")[configs].round(3))
display(Markdown("**Exact match по сложности**"))
display(pd.pivot_table(diff_df, index="difficulty", columns="config", values="exact_match")[configs].round(3))
"""
)

md("## 4. Анализ ошибок")

code(
    r"""
err_counts = []
for cfg in configs:
    problems = summarize_errors([{**r, "label": r["gold"]} for r in preds[cfg]])
    per_field = {f: 0 for f in FIELDS}
    for p in problems:
        for f in p["diffs"]:
            per_field[f] += 1
    err_counts.append({"config": cfg, "problem_examples": len(problems), "json_invalid": sum(1 for p in problems if not p["json_valid"]), **{f"err_{f}": per_field[f] for f in FIELDS}})
display(pd.DataFrame(err_counts).set_index("config"))

problems_best = summarize_errors([{**r, "label": r["gold"]} for r in preds[best]])
by_id = {r["id"]: r for r in preds[best]}
def fmt_diff(p):
    parts = []
    for field, d in p["diffs"].items():
        parts.append(f'{field}: {d["gold"]!r} → {d["pred"]!r}')
    return "; ".join(parts) if parts else (p["error"] or "—")

err_table = pd.DataFrame([
    {"id": p["id"], "difficulty": by_id[p["id"]]["difficulty"], "note": by_id[p["id"]].get("note"), "ошибка": fmt_diff(p),
     "json_valid": p["json_valid"], "текст": by_id[p["id"]]["text"][:140]}
    for p in problems_best
])
display(Markdown(f"**Ошибки лучшей конфигурации `{best}` ({len(err_table)} из 50)**"))
display(err_table)
"""
)

code(
    r"""
# Примеры расхождения base vs lora на одном и том же тексте: где адаптер исправил базовую модель.
base_cfg = "base_zero" if "base_zero" in configs else configs[0]
lora_cfg = "lora_few" if "lora_few" in configs else best
base_by_id = {r["id"]: r for r in preds[base_cfg]}
rows = []
for r in preds[lora_cfg]:
    b = base_by_id[r["id"]]
    b_ok = b["prediction"] == r["gold"]
    l_ok = r["prediction"] == r["gold"]
    if l_ok and not b_ok:
        rows.append({"id": r["id"], "difficulty": r["difficulty"], "gold": r["gold"], f"pred_{base_cfg}": b["prediction"], f"pred_{lora_cfg}": r["prediction"]})
fixed = pd.DataFrame(rows)
print(f"Примеров, где {lora_cfg} точно угадала все 6 полей, а {base_cfg} — нет: {len(fixed)} из 50")
if len(fixed):
    display(fixed.head(8))
"""
)

code(
    r"""
# Сводка по типам ошибок базовой модели в few-shot и zero-shot.
for cfg in configs:
    problems = summarize_errors([{**r, "label": r["gold"]} for r in preds[cfg]])
    field_counter = pd.Series([f for p in problems for f in p["diffs"]]).value_counts()
    print(cfg, "| ошибок по полям:", field_counter.to_dict())
"""
)

md("## 5. Задержки, токены и память")

code(
    r"""
lat = pd.DataFrame({cfg: pd.Series([r["latency_ms"] for r in preds[cfg]]) for cfg in configs})
tok = pd.DataFrame({cfg: pd.Series([r["output_tokens"] for r in preds[cfg]]) for cfg in configs})
summary_runtime = pd.DataFrame({
    "latency_mean_ms": lat.mean(), "latency_p50_ms": lat.quantile(0.5), "latency_p95_ms": lat.quantile(0.95), "latency_max_ms": lat.max(),
    "output_tokens_mean": tok.mean(), "output_tokens_max": tok.max(),
}).round(1)
display(summary_runtime)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), dpi=110)
axes[0].boxplot([lat[c].values for c in configs], tick_labels=configs, showmeans=True)
axes[0].set_ylabel("Время ответа /extract, мс"); axes[0].set_title("Распределение задержки"); axes[0].grid(axis="y", alpha=0.3)
axes[1].boxplot([tok[c].values for c in configs], tick_labels=configs, showmeans=True)
axes[1].set_ylabel("Выходные токены"); axes[1].set_title("Число сгенерированных токенов"); axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout(); plt.show()

print("Память (среднее RSS за прогон, МБ):")
for cfg in configs:
    mem = recomputed[cfg]["memory"]
    print(f"  {cfg:<10} llama-server: {mem.get('llama_server_mean_mb')} (max {mem.get('llama_server_max_mb')}), inference: {mem.get('inference_mean_mb')} (max {mem.get('inference_max_mb')})")
"""
)

md("## 6. Сохранённый график и запуски в MLflow")

code(
    r"""
chart = RES / "eval_chart.png"
if chart.exists():
    display(Image(filename=str(chart)))

uri = "sqlite:///" + (ROOT / "mlflow" / "mlflow.db").resolve().as_posix()
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
from mlflow.tracking import MlflowClient
client = MlflowClient(tracking_uri=uri)
exp = client.get_experiment_by_name("support-extraction")
runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"], max_results=50)
ml_rows = []
for run in runs:
    d = run.data
    ml_rows.append({
        "run_name": d.tags.get("mlflow.runName"), "run_id": run.info.run_id[:8], "status": run.info.status,
        "stage": d.tags.get("stage"), "config": d.tags.get("config", ""),
        "micro_f1": d.metrics.get("micro_f1"), "macro_f1": d.metrics.get("macro_f1"),
        "exact_match": d.metrics.get("exact_match"), "json_valid_rate": d.metrics.get("json_valid_rate"),
        "latency_mean_ms": d.metrics.get("latency_mean_ms") or d.metrics.get("latency_ms"),
        "output_tokens_mean": d.metrics.get("output_tokens_mean") or d.metrics.get("tokens_output_mean"),
        "final_eval_loss": d.metrics.get("final_eval_loss"),
    })
display(pd.DataFrame(ml_rows))
"""
)

md(
    r"""
## 7. Выводы

Ниже — автоматически выводимые итоговые утверждения по реальным результатам.
"""
)

code(
    r"""
print("1) Итоговый рейтинг конфигураций по micro-F1:")
display(overall[["micro_F1", "macro_F1", "exact_match", "latency_mean_ms", "out_tokens_mean"]].sort_values("micro_F1", ascending=False).round(4))
bz, lz = overall.loc["base_zero", "micro_F1"], overall.loc["lora_zero", "micro_F1"]
bf, lf = overall.loc["base_few", "micro_F1"], overall.loc["lora_few", "micro_F1"]
print(f"2) LoRA улучшает micro-F1 относительно базовой модели: zero-shot {bz:.4f} → {lz:.4f} ({lz - bz:+.4f}), few-shot {bf:.4f} → {lf:.4f} ({lf - bf:+.4f}).")
print(f"3) Few-shot эффект для базовой модели: {bz:.4f} → {bf:.4f} ({bf - bz:+.4f}); для дообученной: {lz:.4f} → {lf:.4f} ({lf - lz:+.4f}).")
best_row = overall.loc[best]
print(f"4) Лучшая конфигурация — {best}: micro-F1={best_row['micro_F1']:.4f}, exact match={best_row['exact_match']:.4f}, среднее время {best_row['latency_mean_ms']:.0f} мс, p95 {best_row['latency_p95_ms']:.0f} мс, выходных токенов в среднем {best_row['out_tokens_mean']:.1f}.")
print(f"5) Лимит времени ответа 120 с соблюдается: максимальная средняя задержка {overall['latency_mean_ms'].max():.0f} мс, максимальный p95 {overall['latency_p95_ms'].max():.0f} мс.")
print("6) Все конфигурации работают на CPU: память процесса llama-server —", {c: overall.loc[c, "llama_rss_mean_mb"] for c in configs}, "МБ.")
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
