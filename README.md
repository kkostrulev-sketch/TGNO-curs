# Тикет-Разбор — извлечение полей из обращений в поддержку

Курсовой проект по теме «Сервис на дообученной модели под узкую задачу». Сервис по русскоязычному обращению клиента в поддержку магазина электроники возвращает JSON из шести полей в фиксированном порядке: `category` (`оплата`, `доставка`, `возврат`, `техническая_поддержка`, `аккаунт`), `priority` (`низкий`, `средний`, `высокий`, `критический`), `sentiment` (`негативный`, `нейтральный`, `позитивный`), `order_id` (`ORD-123456` или `null`), `product` (`смартфон`, `ноутбук`, `наушники`, `умные_часы`, `планшет`, `телевизор` или `null`) и `wants_refund` (`true` / `false`).

Основная модель — [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base). Сравниваются четыре конфигурации: базовая и дообученная модель в режимах zero-shot и few-shot. Инференс выполняется локально на CPU через `llama.cpp` с GGUF-версией базовой модели и LoRA-адаптером. Облачные API не используются.

![Извлечение полей из обращения в веб-интерфейсе](screenshots/02_ui_finetuned_zero_fraud.png)

## Данные и обучение

Обучающий и валидационный наборы синтезированы генератором [data/generate_dataset.py](data/generate_dataset.py): [data/train.jsonl](data/train.jsonl) содержит 1600 обращений, [data/val.jsonl](data/val.jsonl) — 200 обращений с другими seed и шаблонами. Тестовый набор — [eval/test.jsonl](eval/test.jsonl): 50 обращений, написанных и размеченных вручную (16 easy, 23 medium, 11 hard). Точных совпадений текстов между train, val и test нет. Распределения и длины промптов разобраны в [notebooks/01_dataset.ipynb](notebooks/01_dataset.ipynb).

Адаптер обучен скриптом [training/train_lora.py](training/train_lora.py) (PEFT + TRL `SFTTrainer`, `completion_only_loss=True`) за одну эпоху: `r=16`, `alpha=32`, `dropout=0.05`, модули `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, learning rate `2e-4`, cosine, `warmup_steps=10`, `weight_decay=0.01`, batch size 1 с накоплением 4, `max_length=800`, seed 42, FP32 и gradient checkpointing. Записаны 400 шагов; обучение заняло 2641,51 с (44,0 мин) на GTX 1660 Ti 6 ГБ, пик CUDA-памяти — 3338,7 МиБ. Итоговые `final_train_loss=0,0002`, `final_eval_loss=0,0003`, `final_eval_token_accuracy=1,0`; обучалось 10 092 544 параметра из 606 142 464 (1,665%). Код и сохранённые выводы — в [notebooks/02_lora_training.ipynb](notebooks/02_lora_training.ipynb), сводка и кривая — в [artifacts/lora_adapter/](artifacts/lora_adapter).

Тяжёлые PEFT-веса `adapter_model.safetensors` и `tokenizer.json` в репозиторий не входят. Компактный GGUF-адаптер [artifacts/lora_adapter.gguf](artifacts/lora_adapter.gguf) (19,28 МБ) и небольшие артефакты обучения закоммичены; веса базовой модели скачиваются с Hugging Face при первом запуске. Экспорт запусков MLflow — [mlflow/experiments.json](mlflow/experiments.json) и [mlflow/experiments.csv](mlflow/experiments.csv).

## Архитектура

![Архитектура сервиса](docs/architecture.png)

[Исходник схемы Mermaid](docs/architecture.mmd)

| Компонент | Назначение и обоснование |
|---|---|
| Веб-интерфейс `ui` | FastAPI отдаёт форму извлечения полей, сравнение четырёх конфигураций, историю и мониторинг. С инференсом и мониторингом общается только по HTTP, модули сервисов и SQLite не импортирует. |
| Инференс `inference` | FastAPI собирает промпт, вызывает `llama-server`, разбирает и нормализует JSON, проверяет схему и пишет запрос в журнал. Скрипт оценки обращается к тому же HTTP API. |
| Хранение `storage` | SQLite в режиме WAL (`data/runtime/service.db`, в Docker — том `db`) хранит журнал запросов, разобранные поля и метрики. Отдельный сервер БД для одного локального экземпляра не требуется. |
| Эксперименты и мониторинг | Сервис `monitor` отдаёт `/metrics/summary` (JSON) и `/metrics` (Prometheus). MLflow в отдельном контейнере хранит запуски обучения и оценки в эксперименте `support-extraction` (том `mlflow-data`). |

`llama-server` (порт 8081) получает GGUF базовой модели из тома `models` и LoRA-адаптер из `./artifacts`. В запросе к `/completion` поле `lora` передаётся всегда: для дообученной модели `[{"id": 0, "scale": 1.0}]`, для базовой — `[{"id": 0, "scale": 0.0}]`, поэтому адаптер включается и выключается per-request без перезапуска сервера.

Промпт состоит из инструкции, обращения и префикса `{"category":`; в few-shot после инструкции добавляются 4 фиксированных примера. Средняя длина промпта в оценке — 648 токенов в zero-shot и 1067 в few-shot. Генерация жадная: `temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.05`, `max_new_tokens=96`, `cache_prompt=true`. Парсер находит первый сбалансированный JSON-объект, нормализует допустимые варианты (`123456` → `ORD-123456`, `умные часы` → `умные_часы`, `"да"` → `true`) и проверяет схему, но не исправляет синтаксис.

## Запуск

Нужны Docker Desktop с Compose, доступ в интернет при первом скачивании модели и CPU. GPU не требуется. Запустите Docker Desktop и из папки проекта выполните:

```bash
docker compose up --build
```

Сначала контейнер `model-init` скачивает GGUF Q8_0 базовой модели (~639 МБ) в том `models`, затем поднимаются `llm`, `inference`, `monitor`, `ui` и `mlflow`.

| Адрес | Назначение |
|---|---|
| http://localhost:8080 | Веб-интерфейс |
| http://localhost:8000/health | Готовность модели и адаптера (`llm_ready`, `adapter_loaded`) |
| http://localhost:8000/docs | Документация HTTP API инференса |
| http://localhost:8001/metrics | Метрики для Prometheus |
| http://localhost:8001/docs | Документация API мониторинга |
| http://localhost:5000 | MLflow UI |

Дождитесь в `/health` значений `llm_ready: true` и `adapter_loaded: true`. Остановка — `Ctrl+C` в терминале с Compose. Обычная пересборка и `docker compose down` сохраняют тома, `docker compose down -v` удалит их вместе с моделью, журналом и запусками MLflow.

Без Docker: Python 3.11, собранный `llama-server` в `PATH` или путь к нему в `LLAMA_SERVER_BIN`, затем `pip install -r requirements-eval.txt` и `python scripts/start_all.py`. Если MLflow не нужен, достаточно `pip install -r requirements.txt` и флага `--skip-mlflow`. Скрипт при отсутствии GGUF скачает его, запустит `llama-server` на 8081 и сервисы на 8000/8001/8080/5000, дождётся health-эндпоинтов и остановит процессы по `Ctrl+C`; логи пишутся в `data/runtime/logs/`.

Для Docker переменные окружения необязательны: пример приведён в [.env.example](.env.example), секреты в репозитории не требуются. Через `.env` настраиваются порты, `LLM_THREADS`, `LLM_MODEL_URL` и `GEN_MAX_NEW_TOKENS`; для локального запуска также `LLAMA_SERVER_BIN`, `LLM_MODEL_PATH` (например, заранее скачанный GGUF) и `LLM_ADAPTER_PATH`. После изменения `.env` перезапустите сервисы.

## Пример запроса

В интерфейсе введите `С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста.`, выберите дообученную модель и zero-shot, нажмите «Извлечь поля». Сервис вернёт:

```json
{"category": "оплата", "priority": "высокий", "sentiment": "негативный", "order_id": "ORD-318704", "product": null, "wants_refund": true}
```

Тот же пример через API из PowerShell:

```powershell
$requestBody = @{ text = 'С меня дважды списали стоимость заказа #318704. Верните лишние деньги, пожалуйста.'; model_variant = 'finetuned'; prompt_mode = 'zero' } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri 'http://localhost:8000/extract' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($requestBody))
```

В ответе есть `answer` (нормализованный JSON), `raw_output`, `json_valid`, `schema_valid`, `latency_ms`, `generation_ms`, `prompt_tokens`, `output_tokens` и `finish_reason`. Поле `model_variant` принимает `finetuned` или `base`, `prompt_mode` — `zero` или `few`. Если адаптер не загружен, запрос `finetuned` получает HTTP 503; ошибка `llama-server` возвращается как HTTP 502.

## Эксперименты и мониторинг

В блоке «Мониторинг» интерфейса показаны число запросов, среднее время, p95, доля отказов, выходные токены, доля валидного JSON и схемы, скорость генерации и разрез по конфигурациям `model_variant/prompt_mode`. По умолчанию eval-запросы (`source=eval`) в сводку не входят; их можно включить параметром `include_eval=true`. Те же показатели сервис отдаёт в JSON (`/metrics/summary`) и в формате Prometheus (`/metrics`). Кнопка «Сравнить 4 конфигурации» прогоняет один и тот же текст через дообученную и базовую модель в zero-shot и few-shot и показывает результаты рядом.

![Сравнение конфигураций и мониторинг](screenshots/05b_ui_compare_full.png)

Оценка запускается скриптом [eval/run_eval.py](eval/run_eval.py), который обращается к инференсу по HTTP с `source=eval`, сохраняет предсказания и метрики в `eval/results/` и логирует запуски в MLflow. В эксперименте `support-extraction` шесть запусков: `lora_train`, `eval_base_zero`, `eval_base_few`, `eval_lora_zero`, `eval_lora_few` и сводный `eval_summary`. У запусков оценки есть параметры, метрики и артефакты `predictions_*.jsonl` и `errors_*.json`; у `eval_summary` — сводные метрики и файлы `eval_results.*`. Повторить серию из корня проекта в локальном окружении с зависимостями `requirements-eval.txt` можно командой:

```powershell
python eval/run_eval.py --inference-url http://127.0.0.1:8000 --test-path eval/test.jsonl --configs base_zero,base_few,lora_zero,lora_few
```

Флаг `--no-mlflow` отключает запись в MLflow. Экспорт запусков в [mlflow/experiments.json](mlflow/experiments.json) и [mlflow/experiments.csv](mlflow/experiments.csv) обновляется командой `python scripts/export_mlflow.py`.

![Прогоны в MLflow](screenshots/10_mlflow_runs.png)

## Результаты

Серия оценки выполнена 25 декабря 2026 года на CPU: `Qwen3-0.6B-Base-Q8_0` в `llama-server` с LoRA-адаптером, 50 тестовых примеров × 4 конфигурации, жадная генерация (`temperature=0`, `top_k=1`, `max_new_tokens=96`). Все 200 запросов завершились без ошибок. Время включает ожидание модели, но не первоначальную загрузку; значения зависят от нагрузки на CPU.

| Конфигурация | Micro-F1 | Exact match (accuracy) | JSON valid | Schema valid | Среднее, с | p95, с | Средний RSS*, МБ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_zero` | 0,4830 | 0,02 (1/50) | 0,96 | 0,96 | 4,37 | 5,33 | 1 073,9 |
| `base_few` | 0,7567 | 0,20 (10/50) | 1,00 | 0,98 | 3,30 | 3,82 | 1 073,9 |
| **`lora_zero`** | **0,9633** | **0,82 (41/50)** | **1,00** | **1,00** | **2,89** | **3,30** | 1 122,3 |
| `lora_few` | 0,9567 | 0,78 (39/50) | 1,00 | 0,98 | 3,29 | 3,73 | 1 084,4 |

\* Средний RSS процесса `llama-server` после каждого запроса; максимум — 1 126,7 МБ. Средний RSS сервиса инференса — 58,5–63,8 МБ (максимум 65,1 МБ). Максимальное время отдельного ответа в серии — 6,21 с (`base_few`), то есть лимит 120 с соблюдается с запасом. Это наблюдение для данной машины и набора, а не гарантия задержки на другом оборудовании.

Лучший результат показала **`lora_zero`**: micro-F1 0,9633, exact match 41/50 (82%), 100% валидных JSON и схемы, минимальное среднее время 2,89 с. Few-shot для дообученной модели не нужен: промпт растёт с 648 до 1067 токенов, среднее время — с 2,89 до 3,29 с, а качество немного снижается (0,9633 → 0,9567). LoRA даёт +0,4803 micro-F1 в zero-shot (0,4830 → 0,9633) и +0,2000 в few-shot (0,7567 → 0,9567), а также сокращает ответ с 88 до 51 токена. Few-shot помогает только базовой модели (+0,2737), но её `priority` остаётся на F1 0,30.

У `lora_zero` 11 неверных полей в 9 примерах из 50: `sentiment` — 5, `priority` — 3, `category` — 3; `order_id`, `product` и `wants_refund` распознаны без ошибок. На hard-подмножестве (11 примеров) micro-F1 равен 0,9242, полностью решены 7 из 11. Предсказания, полные метрики (включая p50, максимум, токены и F1 по полям) и график лежат в [eval/results/eval_results.json](eval/results/eval_results.json), [eval/results/eval_results.csv](eval/results/eval_results.csv), `eval/results/predictions_*.jsonl` и [eval/results/eval_chart.png](eval/results/eval_chart.png); разбор — в [notebooks/03_evaluation.ipynb](notebooks/03_evaluation.ipynb).

## Ограничения

- Train и val синтетические и близки по распределению, поэтому низкий val loss не заменяет проверку на ручном тесте. За пределами тематики магазина электроники и на нестандартных формулировках возможны ошибки: `lora_zero` точно разобрала 41 из 50 тестовых обращений.
- `llama-server` запущен с `--parallel 1` и обрабатывает запросы последовательно. Первая загрузка модели требует интернета; при закрытом доступе к CDN Hugging Face можно заранее скачать GGUF и указать путь в `LLM_MODEL_PATH` для локального запуска.
- Парсер не исправляет невалидный JSON и не восстанавливает пропущенные поля. Синтаксически корректный, но не соответствующий схеме ответ учитывается отдельно в `schema_valid_rate`.
- Журнал приложения в SQLite и MLflow — отдельные хранилища без общей транзакции. При недоступном MLflow `eval/run_eval.py` продолжает оценку без логирования и выводит предупреждение.
- В среде подготовки Docker не был установлен, поэтому `Dockerfile` и `docker-compose.yml` проверены статически, а локальный запуск `scripts/start_all.py` — на реальной модели. Сервис рассчитан на локальный запуск и не содержит аутентификации.

## Структура проекта

```text
inference/              API инференса: промпт, клиент llama.cpp, парсер, валидатор
ui/                     веб-интерфейс и HTTP-прокси /api/*
storage/                SQLite-журнал: schema.sql, repository.py, metrics.py
monitor/                сервис мониторинга: /metrics/summary и /metrics Prometheus
training/train_lora.py  LoRA-дообучение (PEFT + TRL) и логирование в MLflow
data/                   генератор датасета, train.jsonl (1600), val.jsonl (200)
eval/                   test.jsonl (50), metrics.py, run_eval.py, results/
artifacts/              lora_adapter.gguf и небольшие артефакты обучения
notebooks/              01_dataset, 02_lora_training, 03_evaluation (с выводами)
mlflow/                 экспорт запусков experiments.json и experiments.csv
docs/                   architecture.mmd и architecture.png
screenshots/            снимки UI, сравнения, мониторинга, MLflow и pytest
scripts/                start_all.py, download_model.py, export_mlflow.py, ...
docker/                 model-init.Dockerfile (загрузка GGUF в том)
docker-compose.yml      запуск model-init, llm, inference, monitor, ui и mlflow
tests/                  131 pytest-проверка без запуска llama.cpp
```

Проверки без запуска модели: `pip install pytest` и `python -m pytest` (131 тест). Автотесты подменяют `llama-server` и MLflow двойниками, они не заменяют реальный прогон модели.
