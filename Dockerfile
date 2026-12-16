# Образ сервиса с выпущенной моделью.
# Перед сборкой выполните pipeline, чтобы появилась папка releases/ (см. README).
#   docker build -t youth-migration:candidate-v2 .
#   docker run --rm -p 8000:8000 youth-migration:candidate-v2
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RELEASES_DIR=/app/releases \
    REQUEST_LOG_PATH=/app/logs/requests.jsonl

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY ymig/ ymig/
COPY app/ app/
# Только выпущенные модели; current.json определяет версию по умолчанию,
# переменная MODEL_VERSION при запуске контейнера закрепляет другую (откат без пересборки).
COPY --chown=1000:1000 releases/ releases/

ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT

RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown -R app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
