# Тикет-Разбор — структурированное извлечение полей из обращений в поддержку

Курсовой проект: сервис, который по русскоязычному обращению клиента в поддержку магазина электроники возвращает один JSON-объект с шестью полями:

```json
{
  "category": "оплата",
  "priority": "высокий",
  "sentiment": "негативный",
  "order_id": "ORD-318704",
  "product": null,
  "wants_refund": true
}
```

| Поле | Допустимые значения | Правило |
|---|---|---|
| `category` | `оплата`, `доставка`, `возврат`, `техническая_поддержка`, `аккаунт` | Главная тема обращения |
| `priority` | `низкий`, `средний`, `высокий`, `критический` | Срочность по правилам в инструкции промпта |
| `sentiment` | `негативный`, `нейтральный`, `позитивный` | Тональность (сарказм — негативная) |
| `order_id` | `ORD-123456` или `null` | Только 6 цифр после «заказ/№/#»; телефоны, даты и суммы — не заказ |
| `product` | `смартфон`, `ноутбук`, `наушники`, `умные_часы`, `планшет`, `телевизор` или `null` | Товар, названный в обращении |
| `wants_refund` | `true` / `false` | `true` только при явной просьбе вернуть деньги |

Порядок ключей JSON всегда фиксирован: `category → priority → sentiment → order_id → product → wants_refund`.

В основе — базовая языковая модель **Qwen3-0.6B-Base** (0.6 млрд параметров, CPU-only инференс), дообученная методом **LoRA (PEFT)** через `SFTTrainer` из **TRL**. Сервис сравнивает четыре конфигурации: дообученная и базовая модель × zero-shot и few-shot.

---

## 1. Актуальность и цель

Операторы поддержки ежедневно читают тысячи обращений. Ручная сортировка по темам, приоритетам и тональности медленная и субъективная, а готовые LLM слишком тяжёлые для CPU-инфраструктуры. Компактная модель 0.6B, дообученная под узкую задачу извлечения полей, позволяет обрабатывать обращения локально, без внешних API и передачи персональных данных.

**Цель:** разработать и исследовать сервис структурированного извлечения полей из обращений в поддержку на дообученной LoRA-модели Qwen3-0.6B-Base, сравнить её с базовой моделью в режимах zero-shot и few-shot и оформить полный цикл: данные → обучение → инференс → UI → хранение → мониторинг → оценка.

**Задачи:**

1. Сформировать обучающий (1600), валидационный (200) и вручную размеченный тестовый (50) наборы обращений.
2. Реализовать LoRA-дообучение Qwen3-0.6B-Base (PEFT + TRL, `completion_only_loss=True`) с логированием в MLflow.
3. Сконвертировать адаптер в GGUF и поднять CPU-инференс на `llama-server` (база Q8_0 + LoRA-адаптер).
4. Реализовать 4 выделенных компонента: **UI**, **инференс**, **хранение**, **MLflow/мониторинг**; UI общается с инференсом только по HTTP.
5. Провести оценку 4 конфигураций (`base_zero`, `base_few`, `lora_zero`, `lora_few`) на 50 тестовых примерах: F1/точность, время ответа, выходные токены, потребление памяти.
6. Подготовить Dockerfile'ы, `docker-compose.yml`, ноутбуки с сохранёнными выводами, скриншоты, README и Word-отчёт.

---

## 2. Архитектура

Mermaid-схема лежит в [`docs/architecture.mmd`](docs/architecture.mmd), её рендер — [`docs/architecture.png`](docs/architecture.png).

![Архитектура «Тикет-Разбор»](docs/architecture.png)

### 2.1. Выделенные компоненты

| Компонент | Каталог | Порт | Ответственность | Взаимодействие |
|---|---|---|---|---|
| **Интерфейс (UI)** | `ui/` | 8080 | Одностраничный веб-интерфейс: ввод обращения, выбор модели и режима промпта, карточки полей, сырой ответ, история, мониторинг, сравнение 4 конфигураций | Только HTTP к инференсу (`/extract`, `/requests`, `/config`, `/health`) и мониторингу (`/metrics/summary`, `/metrics`, `/health`); не импортирует их код и не обращается к БД |
| **Инференс** | `inference/` | 8000 | Сборка промпта (zero/few-shot), вызов `llama-server`, разбор и нормализация JSON, валидация схемы, запись в журнал | HTTP к `llama-server` (`/completion` с per-request LoRA, `/lora-adapters`, `/health`); SQLite (запись) через `storage/` |
| **Хранение** | `storage/` | — | SQLite (WAL) — журнал запросов/ответов; репозиторий и расчёт метрик | Библиотека без FastAPI; используют инференс (запись), мониторинг (чтение), тесты и скрипт оценки |
| **MLflow / мониторинг** | `monitor/`, `mlflow/` | 8001, 5000 | FastAPI-сервис мониторинга (`/metrics/summary` JSON, `/metrics` Prometheus) + MLflow tracking (эксперимент `support-extraction`) | Мониторинг читает SQLite; MLflow-сервер показывает запуски обучения и оценки |

Дополнительно:

* `llama.cpp server` (порт 8081) — CPU-инференс GGUF-модели Qwen3-0.6B-Base Q8_0 и LoRA-адаптера (отдельный процесс/контейнер `llm`);
* `eval/` — тестовый набор `test.jsonl`, метрики `metrics.py`, скрипт оценки `run_eval.py`;
* `training/train_lora.py` — обучение LoRA-адаптера;
* `data/` — генератор датасета и `train.jsonl` / `val.jsonl`;
* `scripts/` — загрузка модели, запуск всех сервисов одной командой, утилиты;
* `notebooks/` — ноутбуки с сохранёнными выводами (данные, обучение, оценка).

### 2.2. Как формируется ответ модели

1. Инференс собирает промпт: компактная русская инструкция (≈465 токенов) + обращение + `Ответ (JSON):\n{"category":` (few-shot дополнительно добавляет 4 фиксированных примера после инструкции).
2. `llama-server` генерирует продолжение **жадно** (`temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.05`, `max_new_tokens=96`) — так сравнение конфигураций воспроизводимо.
3. Для дообученной модели в запрос передаётся `"lora": [{"id": 0, "scale": 1.0}]`, а для базовой — `"lora": [{"id": 0, "scale": 0.0}]`: адаптер применяется или отключается per-request, без гонок и перезапуска сервера. Поле `lora` передаётся всегда, потому что `llama-server` по умолчанию применяет загруженный через `--lora` адаптер ко всем запросам, и без явного `scale=0.0` базовая конфигурация фактически была бы дообученной.
4. `parser.py` находит первый сбалансированный JSON-объект (снимая возможные ```-обёртки, но **не исправляя синтаксис**), нормализует допустимые варианты (`123456` → `ORD-123456`, `умные часы` → `умные_часы`, `"да"` → `true`) и проверяет схему.
5. Запрос, ответ, метрики (время, токены, `json_valid`, `schema_valid`, ошибка) пишутся в SQLite.

---

## 3. Стек технологий

| Слой | Технологии |
|---|---|
| Модель и обучение | Qwen3-0.6B-Base, PEFT (LoRA), TRL `SFTTrainer`/`SFTConfig`, Transformers, PyTorch, Datasets, Accelerate |
| Инференс | `llama.cpp` (`llama-server`), GGUF Q8_0 + LoRA GGUF, FastAPI, Uvicorn, httpx, Pydantic |
| Хранение | SQLite 3 (WAL), стандартная библиотека `sqlite3` |
| UI | FastAPI + HTML5/CSS/JavaScript (без сборщиков и Node.js) |
| Мониторинг и эксперименты | FastAPI, Prometheus-формат, MLflow 3 (SQLite backend) |
| Данные и анализ | pandas, matplotlib, scikit-learn (метрики), Jupyter (nbformat/nbconvert/ipykernel) |
| Инфраструктура | Docker, Docker Compose, `.env`, Python 3.11 |

---

## 4. Структура репозитория

```text
tgo-support-extractor/
├── .env.example              # пример конфигурации окружения (секреты не коммитятся)
├── .gitignore / .dockerignore
├── docker-compose.yml        # все компоненты + llm + mlflow
├── requirements.txt          # runtime-зависимости сервисов и скриптов
├── requirements-eval.txt     # + MLflow, pandas, matplotlib, scikit-learn
├── requirements-train.txt    # + torch, transformers, peft, trl, datasets, accelerate
├── artifacts/
│   ├── lora_adapter.gguf     # LoRA-адаптер в GGUF, 19,3 МБ (компактный артефакт обучения)
│   └── lora_adapter/         # adapter_config.json, train_summary.json, train_log_history.json, training_curve.png
│                             # (тяжёлые PEFT-веса и tokenizer.json не коммитятся)
├── data/
│   ├── generate_dataset.py   # генератор синтетических train/val
│   ├── train.jsonl           # 1600 обучающих примеров
│   └── val.jsonl             # 200 валидационных примеров
├── eval/
│   ├── test.jsonl            # 50 ручных тестовых примеров (11 hard)
│   ├── metrics.py            # field-level micro/macro F1, exact match, per-field accuracy, ...
│   ├── run_eval.py           # оценка 4 конфигураций через HTTP + MLflow
│   └── results/              # предсказания, eval_results.{json,csv}, eval_chart.png (генерируются)
├── training/
│   └── train_lora.py         # LoRA-дообучение (PEFT + TRL, FP32, MLflow)
├── inference/
│   ├── Dockerfile
│   └── app/                  # config.py, prompts.py, parser.py, llm_client.py, schemas.py, main.py
├── monitor/
│   ├── Dockerfile
│   └── app/main.py           # /health, /metrics/summary, /metrics (Prometheus)
├── ui/
│   ├── Dockerfile
│   └── app/
│       ├── main.py           # HTTP-прокси /api/*
│       └── static/           # index.html, styles.css, app.js, favicon.svg
├── storage/
│   ├── schema.sql            # таблица requests + индексы
│   ├── repository.py         # insert/get/list/count/fetch_metric_rows/delete
│   └── metrics.py            # percentile, summarize_requests
├── scripts/
│   ├── download_model.py     # автоскачивание GGUF (Range/докачка, проверка размера/SHA-256)
│   ├── start_all.py          # запуск всего проекта одной командой
│   ├── export_mlflow.py      # экспорт запусков MLflow в CSV/JSON
│   ├── collect_demo.py       # живые демо-ответы через HTTP для отчёта
│   ├── take_screenshots.py   # скриншоты UI/MLflow/мониторинга/тестов (Playwright + Edge)
│   ├── build_report.py       # сборка Word-отчёта «НЕ СКИДЫВАТЬ.docx»
│   ├── report_*.py           # разделы и данные Word-отчёта (python-docx)
│   ├── render_diagram.py     # рендер Mermaid-схемы
│   └── check_token_lengths.py
├── docker/
│   └── model-init.Dockerfile # init-контейнер загрузки модели
├── notebooks/
│   ├── 01_dataset.ipynb      # анализ данных и длин промптов (с выводами)
│   ├── 02_lora_training.ipynb# обучение LoRA и кривые (с выводами)
│   └── 03_evaluation.ipynb   # оценка 4 конфигураций (с выводами)
├── tests/                    # pytest: парсер, промпты, хранение, API, мониторинг, UI, метрики
├── docs/
│   ├── architecture.mmd      # Mermaid-схема
│   └── architecture.png
├── mlflow/                   # mlflow.db + experiments.csv/json (экспорт запусков)
├── screenshots/              # скриншоты UI, MLflow, мониторинга, тестов
├── НЕ СКИДЫВАТЬ.docx         # итоговый Word-отчёт (генерируется scripts/build_report.py)
└── README.md
```

---

## 5. Быстрый старт

### 5.1. Локальный запуск одной командой (CPU)

Требования: Python 3.11, бинарник `llama-server` из [llama.cpp](https://github.com/ggml-org/llama.cpp) (сборка CPU) в `PATH` или в переменной `LLAMA_SERVER_BIN`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# необязательно: скопируйте .env.example в .env и поменяйте порты/пути
python scripts/start_all.py
```

Что произойдёт:

1. Скрипт прочитает `.env` (если есть).
2. Проверит `LLM_MODEL_PATH` (`models/Qwen3-0.6B-Base-Q8_0.gguf`); **если файла нет — автоматически скачает** GGUF Q8_0 (~639 МБ) с Hugging Face (`LLM_MODEL_URL`, докачка через HTTP Range, проверка размера и опционально SHA-256). Веса в репозитории не хранятся.
3. Запустит `llama-server` с базовой моделью и LoRA-адаптером `artifacts/lora_adapter.gguf` (порт 8081).
4. Запустит `inference` (8000), `monitor` (8001), `ui` (8080) и `mlflow server` (5000) отдельными процессами, дождётся их готовности по health-эндпоинтам.
5. По `Ctrl+C` корректно остановит все процессы.

Адреса после запуска:

| Сервис | Адрес |
|---|---|
| Веб-интерфейс | http://127.0.0.1:8080 |
| Инференс (Swagger) | http://127.0.0.1:8000/docs |
| Мониторинг (Swagger) | http://127.0.0.1:8001/docs |
| Prometheus-метрики | http://127.0.0.1:8001/metrics |
| MLflow UI | http://127.0.0.1:5000 |
| llama.cpp | http://127.0.0.1:8081 |

Флаги: `python scripts/start_all.py --skip-mlflow` — без MLflow UI; `--env-file path` — другой файл окружения. Логи сервисов пишутся в `data/runtime/logs/`.

> **Если модель уже скачана локально** (например, `C:\Users\kkost\models\Qwen3-0.6B-Base-GGUF\Qwen3-0.6B-Base-Q8_0.gguf`), укажите в `.env`:
> `LLM_MODEL_PATH=C:/Users/kkost/models/Qwen3-0.6B-Base-GGUF/Qwen3-0.6B-Base-Q8_0.gguf` и `LLAMA_SERVER_BIN=C:/Users/kkost/llama.cpp-work/bin-cpu/llama-server.exe` — скачивание будет пропущено.

### 5.2. Запуск через Docker Compose

```bash
docker compose up --build
```

Поднимаются сервисы: `model-init` (однократно скачивает GGUF в volume `models`), `llm` (`ghcr.io/ggml-org/llama.cpp:server` с адаптером из `./artifacts`), `inference`, `monitor`, `ui`, `mlflow`. Порты: 8080 (UI), 8000 (инференс), 8001 (мониторинг), 8081 (llama.cpp), 5000 (MLflow). Переменные окружения и порты переопределяются через `.env`.

### 5.3. Переменные окружения

Все настройки — в [`.env.example`](.env.example). Ключевые:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LLM_PORT`, `INFERENCE_PORT`, `MONITOR_PORT`, `UI_PORT`, `MLFLOW_PORT` | 8081, 8000, 8001, 8080, 5000 | Порты сервисов |
| `LLM_BASE_URL` | `http://127.0.0.1:8081` | Адрес llama.cpp для инференса |
| `INFERENCE_URL`, `MONITOR_URL` | `http://127.0.0.1:8000`, `http://127.0.0.1:8001` | Адреса для UI |
| `SERVICE_DB_PATH` | `data/runtime/service.db` | SQLite-журнал |
| `LLAMA_SERVER_BIN` | — | Путь к `llama-server` (локальный запуск) |
| `LLM_MODEL_PATH` / `LLM_MODEL_URL` / `LLM_MODEL_SIZE_BYTES` / `LLM_MODEL_SHA256` | `models/Qwen3-0.6B-Base-Q8_0.gguf` / HF URL / 639446720 / — | GGUF базовой модели и автоскачивание |
| `LLM_ADAPTER_PATH` / `LLM_ADAPTER_ID` / `LLM_ADAPTER_SCALE` | `artifacts/lora_adapter.gguf` / 0 / 1.0 | LoRA-адаптер и его применение в запросе |
| `LLM_CTX_SIZE`, `LLM_THREADS` | 4096, 8 | Контекст и потоки llama.cpp |
| `GEN_MAX_NEW_TOKENS` | 96 | Лимит новых токенов |
| `GEN_TEMPERATURE`, `GEN_TOP_K`, `GEN_TOP_P`, `GEN_REPEAT_PENALTY` | 0, 1, 1.0, 1.05 | Жадная генерация |
| `GEN_CACHE_PROMPT` | `true` | Кэш KV-префикса промпта в llama.cpp |
| `GEN_TIMEOUT_SECONDS`, `UI_TIMEOUT_SECONDS` | 110, 130 | Таймауты (ответ ≤120 с) |
| `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME` | `sqlite:///mlflow/mlflow.db`, `support-extraction` | MLflow |
| `BASE_MODEL_PATH` | `Qwen/Qwen3-0.6B-Base` | HF-путь базовой модели для обучения |
| `HF_TOKEN` | — | Необязательный токен Hugging Face (не коммитится) |

Секреты в репозитории не хранятся: `.env` в `.gitignore`.

---

## 6. HTTP API

### 6.1. Инференс (`:8000`)

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | Статус сервиса, готовность llama.cpp, загружен ли LoRA-адаптер |
| GET | `/config` | Доступные варианты модели, режимы промпта, схема полей, дефолты |
| POST | `/extract` | Извлечение полей из обращения |
| GET | `/requests?limit=&offset=&include_eval=` | Последние записи журнала (без `eval` по умолчанию) |
| GET | `/requests/{request_id}` | Одна запись журнала |

Пример запроса:

```bash
curl -s http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"С меня дважды списали стоимость заказа 318704. Верните лишние деньги!","model_variant":"finetuned","prompt_mode":"zero"}'
```

Тело запроса `POST /extract`:

```json
{
  "text": "С меня дважды списали стоимость заказа 318704. Верните лишние деньги!",
  "model_variant": "finetuned",
  "prompt_mode": "zero",
  "source": "api"
}
```

* `model_variant`: `finetuned` (база + LoRA-адаптер) или `base` (только база);
* `prompt_mode`: `zero` или `few` (4 фиксированных примера);
* `source`: `ui` | `api` | `eval` | `smoke` — используется для фильтрации в мониторинге.

Ответ содержит `request_id`, `answer` (разобранный и нормализованный JSON), `raw_output`, `json_valid`, `schema_valid`, `parse_error`, `latency_ms`, `generation_ms`, `prompt_tokens`, `output_tokens`, `finish_reason`, `generation`. Если запрошен `finetuned`, а адаптер не загружен в `llama-server` — HTTP 503 с записью ошибки в журнал; ошибка llama.cpp — HTTP 502.

### 6.2. Мониторинг (`:8001`)

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | Доступность сервиса и наличие файла журнала |
| GET | `/metrics/summary?window_minutes=0&include_eval=false` | JSON-сводка: запросы, ошибки, латентность (avg/p50/p95/max), токены, ток/с, доли валидного JSON/схемы, разрез по конфигурациям `model_variant/prompt_mode` |
| GET | `/metrics?include_eval=false` | Метрики в текстовом формате Prometheus 0.0.4 (`support_*` gauge) |

### 6.3. UI (`:8080`)

| Метод | Путь | Описание |
|---|---|---|
| GET | `/` | Веб-интерфейс |
| GET | `/api/health` | Проверка UI + доступности инференса и мониторинга (только HTTP) |
| GET | `/api/config` | Прокси `GET /config` инференса |
| POST | `/api/extract` | Прокси `POST /extract` (принудительно `source=ui`) |
| GET | `/api/history?limit=` | Прокси `GET /requests` |
| GET | `/api/monitor/summary?window_minutes=` | Прокси `GET /metrics/summary` |
| GET | `/api/monitor/prometheus` | Прокси `GET /metrics` (для отладки) |

UI не импортирует модули инференса/мониторинга/хранения и не обращается к SQLite — только HTTP-запросы через `httpx`.

---

## 7. Данные

| Набор | Файл | Объём | Как получен |
|---|---|---|---|
| Train | `data/train.jsonl` | 1600 | Синтетический генератор `data/generate_dataset.py` (шаблоны обращений по категориям, приоритетам, тональностям, товарам с падежами, номерам заказов и ловушкам) |
| Val | `data/val.jsonl` | 200 | Тот же генератор, другие seed/шаблоны; пересечений текстов с train нет |
| Test | `eval/test.jsonl` | 50 | **Вручную написаны** и размечены: `id`, `text`, `label`, `difficulty` (16 easy / 23 medium / 11 hard), `note` |

Распределения train (1600): `category` — техническая_поддержка 388, возврат 358, доставка 294, оплата 294, аккаунт 266; `priority` — средний 813, низкий 377, высокий 294, критический 116; `sentiment` — негативный 799, нейтральный 662, позитивный 139; `product = null` у 806; `order_id = null` у 664; `wants_refund = true` у 386.

Тестовый набор (50) сложнее train: `priority` — средний 25, низкий 12, высокий 8, критический 5; `sentiment` — негативный 23, нейтральный 22, позитивный 5; `product = null` у 23; `order_id = null` у 25; `wants_refund = true` у 12. Hard-примеры проверяют мошенничество и телефон-дистрактор (test-010), отрицание возврата («не хочу возврата», test-030), вопрос об условиях возврата без требования денег (test-028), «верните» без денег (test-034), срыв важного срока (test-019), падежи «умных часов» (test-026), смежные категории «аккаунт/оплата» (test-045, test-049), нейтральное описание проблемы (test-033) и длинный многотемный тикет (test-050). Полный анализ — в [`notebooks/01_dataset.ipynb`](notebooks/01_dataset.ipynb).

---

## 8. Обучение LoRA

Скрипт: `training/train_lora.py` (PEFT + TRL `SFTTrainer`/`SFTConfig`).

```powershell
python training/train_lora.py `
  --base-model C:\Users\kkost\models\Qwen3-0.6B-Base `
  --output-dir artifacts/lora_adapter `
  --epochs 1 --batch-size 1 --grad-accum 4 --eval-batch-size 1 `
  --lr 2e-4 --max-length 800 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 `
  --dtype float32 --gradient-checkpointing --eval-strategy epoch `
  --mlflow-tracking-uri sqlite:///mlflow/mlflow.db `
  --experiment-name support-extraction --run-name lora_train
```

Конфигурация:

| Параметр | Значение |
|---|---|
| Базовая модель | `Qwen/Qwen3-0.6B-Base` (606,1 млн параметров) |
| LoRA | `r=16`, `alpha=32`, `dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Обучаемые параметры | **10 092 544** (1.665% от 606 142 464) |
| Формат обучения | `SFTConfig(completion_only_loss=True, packing=False)`; лосс только по токенам ответа после `{"category":` |
| Препроцессинг | `target_prefix(text)` + `expected_completion(label)`; `padding_side="right"`, `pad_token=eos` |
| Батч | per-device 1 × grad accumulation 4 = эффективный 4; 400 шагов на эпоху (1600 примеров) |
| Оптимизация | AdamW, `lr=2e-4`, cosine scheduler, `warmup_steps=10`, `weight_decay=0.01`, seed 42 |
| Точность и память | FP32, gradient checkpointing, `attn_implementation="sdpa"`; PyTorch 2.11+cu128 на GTX 1660 Ti 6 ГБ |
| `max_length` | 800 (максимальная длина примера — 775 токенов; при 704 часть ответов обрезалась/отбрасывалась) |

> **Почему FP32 и `USE_HUB_KERNELS=0`.** На связке PyTorch 2.11+cu128 / CUDA 12.8 FP16-матмул на GTX 1660 Ti оказался в ~7 раз медленнее FP32, поэтому обучение идёт в FP32. Без gradient checkpointing FP32 не помещается в 6 ГБ при эффективном батче >1, поэтому включён gradient checkpointing. `USE_HUB_KERNELS=0` отключает подгрузку `liger-kernels`/`triton` из transformers.

### 8.1. Результаты обучения

| Метрика | Значение |
|---|---|
| Время обучения (1 эпоха, 400 шагов) | **2641,51 с (44,0 мин)** на GTX 1660 Ti 6 ГБ, FP32 + gradient checkpointing |
| Обучаемые параметры | **10 092 544** из 606 142 464 (1,665%) |
| Train loss | **0,0002** (сглаженный на шаге 400); среднее первых 5 записей 0,0349 → последних 5 записей 0,0005 |
| Валидационный loss (`val`, 200 примеров) | **0,0003** |
| Точность токенов ответа на `val` | **1,000** (на шаге 20 — 0,9696) |
| Пик выделенной CUDA-памяти | **3338,7 МиБ** |
| Скорость | 0,606 примеров/с (≈2,03 примера/с на валидации) |
| Артефакты | PEFT-адаптер `adapter_model.safetensors` 38,6 МБ, `adapter_config.json`, токенизатор, `train_summary.json`, `train_log_history.json`, `training_curve.png`; GGUF-адаптер `artifacts/lora_adapter.gguf` — **19,28 МБ** (20 212 288 байт) |
| MLflow | эксперимент `support-extraction`, run `lora_train` (`aaa86a49035c435b8f23ae3460580bd2`) |

Кривая обучения (`artifacts/lora_adapter/training_curve.png`, также в ноутбуке `notebooks/02_lora_training.ipynb`): loss по completion-токенам быстро падает с 0,085 (шаг 20) до 0,013 (шаг 80) и 0,0002 (шаг 400); `eval_loss=0,000325`, `eval_mean_token_accuracy=1,0`. Столь низкие значения на синтетической валидации объясняются тем, что `val` распределён так же, как `train`; они подтверждают, что адаптер усвоил формат и правила, но **не** заменяют оценку обобщения на ручном тесте (`eval/test.jsonl`, раздел 9).

Длины: `max_length=800` покрыл 100% пар prompt+completion (`train` max 775, `val` max 751); в логе нет предупреждений `check_lengths` и отброшенных примеров (400 шагов × эффективный батч 4 = 1600 примеров).

### 8.2. Конвертация адаптера в GGUF

```powershell
git clone https://github.com/ggml-org/llama.cpp
python llama.cpp/convert_lora_to_gguf.py `
  --base C:\Users\kkost\models\Qwen3-0.6B-Base `
  artifacts/lora_adapter `
  --outfile artifacts/lora_adapter.gguf --outtype f16
```

В репозитории хранится компактный GGUF-адаптер `artifacts/lora_adapter.gguf` (19,28 МБ) и небольшие артефакты обучения (`adapter_config.json`, `train_summary.json`, `train_log_history.json`, `training_curve.png`). Тяжёлые PEFT-веса `adapter_model.safetensors` (38,6 МБ) и `tokenizer.json` (11,4 МБ) не коммитятся (исключены `.gitignore`), а веса базовой модели (639 МБ) скачиваются автоматически при первом запуске.

---

## 9. Оценка качества

Скрипт: `eval/run_eval.py` (обращается к инференсу по HTTP, `source=eval`).

```powershell
python eval/run_eval.py `
  --inference-url http://127.0.0.1:8000 `
  --test-path eval/test.jsonl `
  --configs base_zero,base_few,lora_zero,lora_few `
  --mlflow-tracking-uri sqlite:///mlflow/mlflow.db
```

### 9.1. Метрики

* **Основная метрика — field-level micro-F1** по парам `поле=значение` (включая `null`, например `product=null`): каждое из 6 полей каждого из 50 примеров даёт эталонную пару; TP — точное совпадение пары (значение и тип), FP — лишняя/неверная пара, FN — пропущенная. Невалидный JSON даёт 0 предсказанных пар. Такая метрика штрафует за любое неверное поле, пропуск, лишний ключ и сломанный JSON.
* **macro-F1** — среднее F1 по шести полям (каждое поле рассматривается как класс «значение поля»).
* **exact match** — доля примеров, где все 6 полей совпали.
* **per-field accuracy / precision / recall / F1** — по каждому полю.
* **json_valid_rate**, **schema_valid_rate**, **error_rate** — техническое качество ответа.
* **Время ответа**: mean / p50 / p95 / max полного времени HTTP-запроса `/extract` (включая llama.cpp), мс.
* **Tokens**: среднее число выходных токенов, суммарно, среднее число токенов промпта, ток/с.
* **Память**: RSS (МБ) процессов `llama-server` и сервиса инференса (замер через `psutil` во время прогона).

### 9.2. Результаты

Прогон от 2026-12-25: 50 примеров × 4 конфигурации = 200 запросов к `POST /extract` (последовательно, один клиент), `llama-server` на CPU с `Qwen3-0.6B-Base-Q8_0` и GGUF LoRA-адаптером, жадная генерация (`temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.05`, `max_new_tokens=96`, `cache_prompt=true`). Все 200 запросов завершились без ошибок (`error_rate=0.0`).

**Качество (n=50, 300 эталонных пар «поле=значение» на конфигурацию):**

| Конфигурация | micro-F1 | macro-F1 | exact match | field accuracy | JSON valid | schema valid | TP / FP / FN |
|---|---|---|---|---|---|---|---|
| `base_zero` | 0,4830 | 0,4830 | 0,0200 (1/50) | 0,4733 | 0,96 (48/50) | 0,96 (48/50) | 142 / 146 / 158 |
| `base_few` | 0,7567 | 0,7567 | 0,2000 (10/50) | 0,7567 | 1,00 (50/50) | 0,98 (49/50) | 227 / 73 / 73 |
| **`lora_zero`** | **0,9633** | **0,9633** | **0,8200 (41/50)** | **0,9633** | 1,00 (50/50) | 1,00 (50/50) | 289 / 11 / 11 |
| `lora_few` | 0,9567 | 0,9567 | 0,7800 (39/50) | 0,9567 | 1,00 (50/50) | 0,98 (49/50) | 287 / 13 / 13 |

**Скорость, токены и память (среднее по 50 запросам):**

| Конфигурация | Latency mean, мс | p50, мс | p95, мс | max, мс | Токенов ответа | Токенов промпта | Ток/с | RSS llama-server, МБ | RSS inference, МБ | Время прогона, с |
|---|---|---|---|---|---|---|---|---|---|---|
| `base_zero` | 4374,26 | 4483,74 | 5329,14 | 5971,63 | 88,16 | 647,58 | 20,20 | 1073,9 | 63,8 | 224,6 |
| `base_few` | 3299,10 | 3258,62 | 3818,62 | 6206,25 | 51,00 | 1066,58 | 15,62 | 1073,9 | 63,4 | 172,0 |
| **`lora_zero`** | **2889,88** | **2878,59** | **3297,07** | **3887,69** | 50,54 | 647,58 | 17,51 | 1122,3 | 58,6 | 150,9 |
| `lora_few` | 3291,81 | 3282,33 | 3727,12 | 4204,82 | 50,46 | 1066,58 | 15,33 | 1084,4 | 58,5 | 170,3 |

Латентность — полное время HTTP-запроса `POST /extract` (включая обращение к `llama-server`); память — RSS процессов во время прогона (замер `psutil` после каждого запроса). Время ответа с запасом укладывается в лимит 120 с; RSS `llama-server` ~1,1 ГБ, сервиса инференса ~60 МБ.

**F1 по полям:**

| Поле | `base_zero` | `base_few` | `lora_zero` | `lora_few` |
|---|---|---|---|---|
| `category` | 0,5102 | 0,8000 | 0,9400 | 0,9800 |
| `priority` | 0,4694 | 0,3000 | 0,9400 | 0,8000 |
| `sentiment` | 0,5714 | 0,7000 | 0,9000 | 0,9600 |
| `order_id` | 0,5510 | 0,9400 | 1,0000 | 1,0000 |
| `product` | 0,4898 | 0,9600 | 1,0000 | 1,0000 |
| `wants_refund` | 0,3061 | 0,8400 | 1,0000 | 1,0000 |

**Разрез по сложности (micro-F1 / exact match):**

| Сложность | n | `base_zero` | `base_few` | `lora_zero` | `lora_few` |
|---|---|---|---|---|---|
| easy | 16 | 0,3111 / 0,0000 | 0,8125 / 0,1875 | 0,9896 / 0,9375 | 0,9896 / 0,9375 |
| medium | 23 | 0,5797 / 0,0435 | 0,7826 / 0,2609 | 0,9638 / 0,8261 | 0,9493 / 0,7391 |
| hard | 11 | 0,5152 / 0,0000 | 0,6212 / 0,0909 | 0,9242 / 0,6364 | 0,9242 / 0,6364 |

**Выводы:**

* **Лучшая конфигурация — `lora_zero`**: micro-F1 0,9633, exact match 0,82 (41 из 50), 100% валидных JSON и схемы, минимальная латентность (среднее 2,89 с, p95 3,30 с). Few-shot для дообученной модели не нужен: он увеличивает промпт с 648 до 1067 токенов, замедляет ответ (2,89 → 3,29 с) и чуть снижает качество (0,9633 → 0,9567; exact 41 → 39).
* **Эффект LoRA**: в zero-shot micro-F1 +0,4803 (0,4830 → 0,9633), в few-shot +0,2000 (0,7567 → 0,9567). Адаптер также убирает невалидный JSON (0,96 → 1,00) и сокращает ответ с 88 до 51 токена.
* **Few-shot для базовой модели** даёт +0,2737 micro-F1 (0,4830 → 0,7567) и поднимает exact match с 1 до 10 примеров, но `priority` остаётся на 0,30, а `order_id`/`product` растут до 0,94/0,96 — база в few-shot копирует формат примеров, но плохо ранжирует приоритет и тональность.
* **Ошибки `lora_zero`** — 11 неверных полей в 9 примерах из 50: `sentiment` (5: test-006, test-013, test-021, test-033, test-035), `priority` (3: test-013, test-034, test-049), `category` (3: test-023, test-049, test-050). По `order_id`, `product` и `wants_refund` ошибок нет; 7 из 11 hard-примеров решены полностью.
* **Технические сбои**: у `base_zero` 2 невалидных JSON (test-037, test-038); у `base_few` (test-047) и `lora_few` (test-017, `priority="позитивный"`) — по одному ответу, валидному по JSON, но не прошедшему схему.
* **Оговорка**: macro-F1 численно совпал с micro-F1 во всех конфигурациях: у каждого поля одинаковое число эталонных пар (50), а пропуск ключей возможен только при полностью невалидном JSON (сразу по всем полям), поэтому веса полей в micro-F1 равны.

Предсказания по каждому примеру и разбор ошибок: `eval/results/predictions_*.jsonl`, `eval/results/eval_results.json`, `eval/results/eval_results.csv`, график `eval/results/eval_chart.png`, ноутбук [`notebooks/03_evaluation.ipynb`](notebooks/03_evaluation.ipynb). Запуски обучения и оценки — в MLflow-эксперименте `support-extraction` (экспорт: `mlflow/experiments.csv`, `mlflow/experiments.json`).

---

## 10. Мониторинг и MLflow

* **Сервис мониторинга** (`monitor/`, порт 8001) читает SQLite-журнал инференса и отдаёт `/metrics/summary` (JSON) и `/metrics` (Prometheus). По умолчанию eval-прогоны (`source=eval`) исключаются, чтобы не искажать живые метрики; включаются флагом `include_eval=true`.
* **UI** показывает сводку мониторинга (запросы, среднее время, p95, отказы, токены, доля валидного JSON/схемы, разрез по конфигурациям) и ссылку на Prometheus-эндпоинт.
* **MLflow** (эксперимент `support-extraction`):
  * `lora_train` — параметры обучения, `final_train_loss`, `final_eval_loss`, `final_eval_token_accuracy`, `train_runtime_sec`, `trainable_params`, артефакты `training_curve.png`, `train_log_history.json`;
  * `eval_base_zero`, `eval_base_few`, `eval_lora_zero`, `eval_lora_few` — параметры конфигурации, все метрики качества/латентности/памяти, `duration_sec` (фактическое время прогона), артефакты `predictions_*.jsonl`, `errors_*.json`;
  * `eval_summary` — сводные `micro_f1_*`, `latency_mean_ms_*`, `best_micro_f1`, `duration_sec` (сумма времени четырёх прогонов).
* Запуски открываются до старта обучения/оценки, поэтому `Duration` в MLflow UI совпадает с фактическим временем; в экспорте `duration_sec` — время вычислений (для обучения `train_runtime_sec`, для оценки `duration_sec`), `run_window_sec` — окно run.
* Экспорт запусков: `python scripts/export_mlflow.py` → `mlflow/experiments.csv`, `mlflow/experiments.json`.

---

## 11. Тесты

```powershell
pip install pytest
python -m pytest
```

Покрытие (131 тест, без запуска llama.cpp — клиент подменяется двойником):

* `tests/test_parser.py` — извлечение JSON (объяснения, ```-обёртки, невалидный синтаксис не «ремонтируется»), нормализация `order_id`/`product`/`wants_refund`, валидация схемы;
* `tests/test_llm_client.py` — per-request LoRA: для дообученной модели `scale=1.0`, для базовой явно `scale=0.0`; разбор ответа `/completion` (`eos`/`length`, токены, время);
* `tests/test_prompts.py` — порядок полей и ключей, инструкция, zero/few-shot, эталонный completion;
* `tests/test_storage.py` — SQLite: insert/get/list/count/fetch/delete, фильтрация eval, `percentile`, `summarize_requests`;
* `tests/test_inference_api.py` — `/health`, `/config`, `/extract` (finetuned/base/few/zero), невалидный JSON, 503 без адаптера, 502 при ошибке LLM, валидация 422, журнал `/requests`;
* `tests/test_monitor.py` — `/health`, `/metrics/summary` (окно, include_eval, разрез по конфигурациям), `/metrics` Prometheus, экранирование меток;
* `tests/test_ui.py` — сквозной тест UI → инференс/мониторинг через HTTP (MockTransport → TestClient): health, config, extract, history, summary, 503/502/504, недоступность мониторинга; скрытие заглушки «Здесь появится JSON.» атрибутом `hidden` и вывод результата сравнения в карточку «Результат»;
* `tests/test_eval_metrics.py` — micro/macro F1, exact match, per-field метрики, `null` vs пропущенный ключ, `bool` vs `int`, память/латентность, `summarize_errors`;
* `tests/test_run_eval.py` — скрипт оценки: маппинг эталона `gold` → `label` для метрик, HTTP-ошибки как пропущенные примеры, полный прогон `main()` через `httpx.MockTransport` с записью файлов результатов.

---

## 12. Ноутбуки и скриншоты

* `notebooks/01_dataset.ipynb` — распределения, пересечения, длины промптов в токенах, обоснование `max_length=800` и `max_new_tokens=96`.
* `notebooks/02_lora_training.ipynb` — конфигурация LoRA, реальные метрики обучения, кривая лосса.
* `notebooks/03_evaluation.ipynb` — расчёт метрик по сохранённым предсказаниям, сравнительные таблицы и графики 4 конфигураций, разбор ошибок по hard-примерам.
* `screenshots/` — 12 скриншотов, снятых Playwright по живому стенду: `01_ui_start` (стартовый экран, история и мониторинг), `02_ui_finetuned_zero_fraud` (дообученная модель, мошенничество с телефоном-дистрактором), `03_ui_finetuned_few_return_question` (вопрос об условиях возврата), `04_ui_base_zero_fraud` (базовая модель на том же запросе), `05_ui_compare_4_configs` / `05b_ui_compare_full` (сравнение 4 конфигураций), `06_ui_monitoring`, `07_ui_validation_error`, `08_mlflow_home`, `09_mlflow_experiments`, `10_mlflow_runs`, `11_pytest_results`.

### 12.1. Word-отчёт

Итоговый отчёт `НЕ СКИДЫВАТЬ.docx` собирается из реальных артефактов проекта (метрик обучения и оценки, экспорта MLflow, живых демо-ответов и скриншотов):

```powershell
python scripts/collect_demo.py --inference-url http://127.0.0.1:8000 --out data/runtime/demo_results.json
python scripts/take_screenshots.py --ui-url http://127.0.0.1:8080 --mlflow-url http://127.0.0.1:5000 --out-dir screenshots --include-mlflow --include-tests
python scripts/build_report.py
```

`build_report.py` создаёт `НЕ СКИДЫВАТЬ.docx` в корне проекта и копирует его на рабочий стол (отключается флагом `--no-desktop`, альтернативный путь — `--output`). Отчёт содержит задачу и метрики, архитектуру, эксперименты MLflow, живую демонстрацию (включая неудобный запрос), объяснение изменения в произвольном файле (`inference/app/parser.py`, `scripts/report_part4.py`) и приложение с командами воспроизведения.

---

## 13. Ограничения и примечания

* Модель 0.6B и CPU-инференс: в eval среднее время ответа 2,9 с (`lora_zero`) — 4,4 с (`base_zero`), p95 не выше 5,3 с, максимум 6,2 с (лимит 120 с соблюдается с запасом); на слабом CPU время больше.
* `llama-server` с `--parallel 1` обрабатывает запросы последовательно — это осознанный выбор для стабильной латентности на CPU.
* Парсер не «ремонтирует» невалидный JSON: такие ответы честно попадают в метрику `json_valid_rate`.
* Сеть: в инфраструктуре, где готовился проект, CDN Hugging Face был недоступен, поэтому для локального запуска использовался заранее скачанный GGUF; код автоскачивания (`scripts/download_model.py`, `docker/model-init`) поддерживает докачку и проверку размера/SHA-256.
* Docker в среде подготовки отсутствовал — `Dockerfile`'ы и `docker-compose.yml` написаны, но проверены только статически и локальным запуском тех же команд без Docker.
* GitHub-репозиторий не опубликован (нет токена/авторизации); проект ведётся в локальном git с осмысленной историей коммитов, команды публикации — в разделе 14.

---

## 14. Публикация репозитория

```bash
git remote add origin https://github.com/<user>/tgo-support-extractor.git
git push -u origin main
```

Перед публикацией убедитесь, что `.env` не добавлен в индекс (`git status`), а `artifacts/lora_adapter.gguf` имеет размер меньше лимита GitHub (100 МБ).
