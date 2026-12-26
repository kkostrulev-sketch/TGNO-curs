-- Схема SQLite для сервиса «Тикет-Разбор».
-- Хранятся все запросы к инференсу, включая прогоны eval (source='eval').

CREATE TABLE IF NOT EXISTS requests (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id        TEXT    NOT NULL UNIQUE,
    created_at        TEXT    NOT NULL,              -- UTC, ISO-8601
    source            TEXT    NOT NULL DEFAULT 'api', -- ui | api | eval | smoke
    endpoint          TEXT    NOT NULL DEFAULT '/extract',
    input_text        TEXT    NOT NULL,
    model_variant     TEXT    NOT NULL,              -- finetuned | base
    prompt_mode       TEXT    NOT NULL,              -- zero | few
    model_id          TEXT    NOT NULL DEFAULT '',
    raw_output        TEXT,
    parsed_json       TEXT,                          -- JSON-строка или NULL
    json_valid        INTEGER NOT NULL DEFAULT 0,
    schema_valid      INTEGER NOT NULL DEFAULT 0,
    category          TEXT,
    priority          TEXT,
    sentiment         TEXT,
    order_id          TEXT,
    product           TEXT,
    wants_refund      INTEGER,                       -- 0/1/NULL
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    latency_ms        REAL    NOT NULL DEFAULT 0,
    generation_ms     REAL,
    finish_reason     TEXT,
    error             TEXT,
    client_ip         TEXT
);

CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at);
CREATE INDEX IF NOT EXISTS idx_requests_source ON requests(source);
CREATE INDEX IF NOT EXISTS idx_requests_variant_mode ON requests(model_variant, prompt_mode);
