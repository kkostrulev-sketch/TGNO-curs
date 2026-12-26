# Инициализационный контейнер: скачивает GGUF базовой модели в общий volume.
# Веса моделей в репозитории не хранятся — они загружаются при первом запуске.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /work
RUN pip install --no-cache-dir "httpx>=0.27,<1.0"
COPY scripts/__init__.py ./scripts/__init__.py
COPY scripts/download_model.py ./scripts/download_model.py

# В контейнере PROJECT_ROOT = /work, поэтому абсолютные пути задаются через env.
ENV LLM_MODEL_PATH=/models/Qwen3-0.6B-Base-Q8_0.gguf

ENTRYPOINT ["python", "-m", "scripts.download_model"]
