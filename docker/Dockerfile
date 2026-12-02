# syntax=docker/dockerfile:1
# Single stage on purpose: one container, one process, no GPU (spec 2).
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MOODLENS_DATABASE_URL=sqlite:////data/moodlens.db \
    MOODLENS_ARTIFACTS_DIR=/app/training/artifacts

WORKDIR /app

# Dependency layer first so source edits do not reinstall the world.
COPY pyproject.toml README.md ./
COPY backend ./backend
COPY training/artifacts ./training/artifacts
RUN pip install -q --upgrade pip && pip install -q -e ".[serve-onnx]"

# Non-root: the container only needs to write /data.
RUN useradd --create-home --uid 10001 moodlens \
    && mkdir -p /data \
    && chown -R moodlens:moodlens /data /app
USER moodlens

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
