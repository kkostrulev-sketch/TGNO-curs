# Образ веб-интерфейса (выделенный компонент «Интерфейс»).
# UI общается с инференсом и мониторингом исключительно по HTTP.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY ui ./ui

RUN useradd --create-home --uid 10003 appuser \
    && chown -R appuser:appuser /app
USER appuser

ENV INFERENCE_URL=http://inference:8000 \
    MONITOR_URL=http://monitor:8001

EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "uvicorn", "ui.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
