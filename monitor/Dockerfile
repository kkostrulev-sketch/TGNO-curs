# Образ сервиса мониторинга (выделенный компонент «MLflow/мониторинг»).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY storage ./storage
COPY monitor ./monitor

RUN useradd --create-home --uid 10002 appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /app /data
USER appuser

ENV SERVICE_DB_PATH=/data/service.db

EXPOSE 8001
HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=4); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "uvicorn", "monitor.app.main:app", "--host", "0.0.0.0", "--port", "8001"]
