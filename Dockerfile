FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    MODEL_BASE_DIR=/app/models \
    ARTIFACTS_DIR=/app/artifacts \
    INFERENCE_LOG_PATH=/app/logs/inference_events.jsonl \
    LOG_LEVEL=INFO \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-strategy unsafe-best-match -r requirements.txt || \
    pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/

# Non-root user; model weights are mounted at runtime via /app/models (never baked into image)
RUN groupadd --gid 10001 appgroup && \
    useradd --uid 10001 --gid appgroup --shell /bin/false --create-home appuser && \
    mkdir -p /app/artifacts /app/logs /app/models && \
    chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
