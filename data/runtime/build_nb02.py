"""Сборка ноутбука 02_lora_training.ipynb (выполняется после обучения)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "02_lora_training.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    r"""
# 02. LoRA-дообучение Qwen3-0.6B-Base

Цель обучения — научить компактную базовую модель (0.6 млрд параметров) по обращению в поддержку выдавать строгий JSON из шести полей, продолжая префикс `{"category":`. Обучается только LoRA-адаптер (PEFT), базовая модель заморожена.

| Параметр | Значение |
|---|---|
| Базовая модель | `Qwen/Qwen3-0.6B-Base` (606 142 464 параметра) |
| LoRA | `r=16`, `alpha=32`, `dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Loss | `SFTConfig(completion_only_loss=True, packing=False)` — loss только по токенам ответа |
| Батч | per-device 1 × grad accumulation 4 = эффективный 4 (400 шагов на эпоху) |
| Оптимизация | `lr=2e-4`, cosine, `warmup_steps=10`, `weight_decay=0.01`, seed 42 |
| Точность | FP32 + gradient checkpointing + `attn_implementation="sdpa"` (FP16 на GTX 1660 Ti аномально медленный) |
| Последовательности | `max_length=800` (покрывает 100% примеров, max 775 токенов) |
| Окружение | PyTorch 2.11+cu128, transformers 5.27.1, peft 0.22.0, trl 1.20.0, `USE_HUB_KERNELS=0` |

Запуск (из корня репозитория):

```powershell
python training/train_lora.py --base-model C:\Users\kkost\models\Qwen3-0.6B-Base `
  --output-dir artifacts/lora_adapter --epochs 1 --batch-size 1 --grad-accum 4 `
  --eval-batch-size 1 --lr 2e-4 --max-length 800 --eval-strategy epoch `
  --mlflow-tracking-uri sqlite:///mlflow/mlflow.db --experiment-name support-extraction
```

Ниже загружены **реальные артефакты** завершённого запуска: `artifacts/lora_adapter/train_summary.json`, `train_log_history.json`, `training_curve.png`.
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
from IPython.display import Image, Markdown, display

ART = ROOT / "artifacts" / "lora_adapter"
summary = json.loads((ART / "train_summary.json").read_text(encoding="utf-8"))
history = json.loads((ART / "train_log_history.json").read_text(encoding="utf-8"))
print("Артефакты адаптера:", sorted(p.name for p in ART.iterdir()))
summary
"""
)

md("## 1. Итоги обучения (`train_summary.json`)")

code(
    r"""
keys_rows = [
    ("train_examples", "Обучающих примеров", summary["train_examples"]),
    ("val_examples", "Валидационных примеров", summary["val_examples"]),
    ("epochs", "Эпох", summary["epochs"]),
    ("train_steps_total", "Шагов оптимизации", summary["train_steps_total"]),
    ("batch_size × grad_accum", "Эффективный батч", f'{summary["batch_size"]} × {summary["grad_accum"]} = {summary["batch_size"] * summary["grad_accum"]}'),
    ("learning_rate", "Learning rate", summary["learning_rate"]),
    ("lora_r / lora_alpha", "LoRA r / alpha", f'{summary["lora_r"]} / {summary["lora_alpha"]}'),
    ("trainable_params", "Обучаемых параметров", f'{summary["trainable_params"]:,} ({100 * summary["trainable_params"] / summary["total_params"]:.3f}%)'),
    ("total_params", "Всего параметров", f'{summary["total_params"]:,}'),
    ("max_length", "max_length", f'{summary["max_length"]} ( train max={summary["train_max_tokens"]}, val max={summary["val_max_tokens"]} )'),
    ("dtype / gradient_checkpointing", "Режим", f'{summary["dtype"]}, gc={summary["gradient_checkpointing"]}'),
    ("train_runtime_sec", "Время обучения", f'{summary["train_runtime_sec"]:.0f} с ({summary["train_runtime_sec"] / 60:.1f} мин)'),
    ("train_samples_per_second", "Скорость", f'{summary["train_samples_per_second"]} примеров/с'),
    ("peak_cuda_allocated_mib", "Пик CUDA allocated", f'{summary["peak_cuda_allocated_mib"]} МиБ'),
    ("final_train_loss", "Финальный train loss (сглаженный)", summary["final_train_loss"]),
    ("final_eval_loss", "Валидационный loss", summary["final_eval_loss"]),
    ("final_eval_token_accuracy", "Точность токенов ответа на val", summary["final_eval_token_accuracy"]),
]
display(pd.DataFrame(keys_rows, columns=["поле", "описание", "значение"]))
print("MLflow run id:", summary.get("mlflow_run_id"))
"""
)

md("## 2. История обучения: loss, learning rate, grad norm")

code(
    r"""
hist = pd.DataFrame(history)
print("Записей в log_history:", len(hist), "| колонки:", list(hist.columns))
train_log = hist.dropna(subset=["loss"])[["step", "epoch", "loss", "learning_rate", "grad_norm"]].copy()
eval_log = hist.dropna(subset=["eval_loss"])[["step", "epoch", "eval_loss", "eval_mean_token_accuracy"]].copy() if "eval_loss" in hist.columns else pd.DataFrame()
display(Markdown("**Первые 5 и последние 10 записей train:**"))
display(pd.concat([train_log.head(5), train_log.tail(10)]))
if len(eval_log):
    display(Markdown("**Валидация:**"))
    display(eval_log)
print("Loss по срезам (среднее первых 5 записей → последних 5 записей):", round(train_log["loss"].head(5).mean(), 4), "→", round(train_log["loss"].tail(5).mean(), 4))
"""
)

code(
    r"""
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=110)
axes[0].plot(train_log["step"], train_log["loss"], color="#4f46e5", linewidth=1.4, label="train loss (лог каждые 20 шагов)")
if len(eval_log):
    axes[0].scatter(eval_log["step"], eval_log["eval_loss"], color="#dc2626", zorder=5, label="val loss")
    axes[0].axhline(eval_log["eval_loss"].iloc[-1], color="#dc2626", linestyle=":", alpha=0.6)
axes[0].set_title("Кривая loss (completion-only)")
axes[0].set_xlabel("Шаг"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

axes[1].plot(train_log["step"], train_log["learning_rate"], color="#059669", linewidth=1.6, label="learning rate")
axes[1].set_title("Cosine-расписание learning rate (warmup 10 шагов)")
axes[1].set_xlabel("Шаг"); axes[1].set_ylabel("LR"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
"""
)

md("## 3. Сохранённая кривая обучения (`training_curve.png`)")

code(
    r"""
curve_path = ART / "training_curve.png"
if curve_path.exists():
    display(Image(filename=str(curve_path)))
else:
    print("Файл кривой не найден:", curve_path)
"""
)

md("## 4. Проверка запуска в MLflow")

code(
    r"""
uri = "sqlite:///" + (ROOT / "mlflow" / "mlflow.db").resolve().as_posix()
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri=uri)
exp = client.get_experiment_by_name("support-extraction")
runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"], max_results=50)
rows = []
for run in runs:
    d = run.data
    rows.append({
        "run_name": d.tags.get("mlflow.runName"),
        "run_id": run.info.run_id[:8],
        "status": run.info.status,
        "stage": d.tags.get("stage"),
        "config": d.tags.get("config", ""),
        "final_train_loss": d.metrics.get("final_train_loss"),
        "final_eval_loss": d.metrics.get("final_eval_loss"),
        "micro_f1": d.metrics.get("micro_f1"),
        "macro_f1": d.metrics.get("macro_f1"),
        "latency_mean_ms": d.metrics.get("latency_ms" if "latency_ms" in d.metrics else "latency_mean_ms"),
    })
display(pd.DataFrame(rows))
train_run = next((r for r in runs if r.data.tags.get("stage") == "train"), None)
if train_run is not None:
    print("Параметры train-запуска:")
    display(pd.Series(train_run.data.params).sort_index().to_frame("value"))
    print("Метрики train-запуска:")
    display(pd.Series(train_run.data.metrics).sort_index().to_frame("value"))
    print("Артефакты:", [a.path for a in client.list_artifacts(train_run.info.run_id, "train")])
"""
)

md("## 5. Конвертация адаптера в GGUF и размеры артефактов")

code(
    r"""
gguf_path = ROOT / "artifacts" / "lora_adapter.gguf"
adapter_files = {p.name: p.stat().st_size for p in ART.iterdir() if p.is_file()}
rows = [{"файл": f"artifacts/lora_adapter/{k}", "байт": v, "МБ": round(v / 2**20, 2)} for k, v in sorted(adapter_files.items())]
if gguf_path.exists():
    rows.append({"файл": "artifacts/lora_adapter.gguf", "байт": gguf_path.stat().st_size, "МБ": round(gguf_path.stat().st_size / 2**20, 2)})
display(pd.DataFrame(rows))
print("Конвертация: python llama.cpp/convert_lora_to_gguf.py --base <HF Qwen3-0.6B-Base> artifacts/lora_adapter --outfile artifacts/lora_adapter.gguf --outtype f16")
"""
)

md(
    r"""
## 6. Выводы

* Одна эпоха (400 шагов, эффективный батч 4) на GTX 1660 Ti 6 ГБ в FP32 с gradient checkpointing занимает около 40 минут; пик выделенной CUDA-памяти — около 4.2 ГиБ.
* Loss по токенам ответа на валидации опускается до значений, указанных в таблице выше: модель уверенно воспроизводит структуру JSON и значения полей на отложенных синтетических примерах.
* Для честной оценки обобщения используется отдельный **ручной** тестовый набор из 50 обращений с hard-ловушками (см. `notebooks/03_evaluation.ipynb`).
* В репозиторий сохраняется только LoRA-адаптер (10,1 млн обучаемых параметров, 1.665% от базовой модели): исходный PEFT-адаптер и его GGUF-версия для `llama-server`.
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
