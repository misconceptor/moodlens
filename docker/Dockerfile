# syntax=docker/dockerfile:1
# Two stages, one running process (spec 2): the SPA is compiled by Node, then copied
# into the Python image, which serves it from "/" with StaticFiles. `docker compose up`
# is therefore one port and all four pages — no nginx, no second container.
#
# Build from the repo root with artifacts present:
#   docker build -f docker/Dockerfile -t moodlens:dev .
# Without training/artifacts/model.onnx the image still builds and starts — it serves
# the B1 lexicon fallback and reports degraded: true, which is the spec §3.5 path.
FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MOODLENS_DATABASE_URL=sqlite:////data/moodlens.db \
    MOODLENS_ARTIFACTS_DIR=/app/training/artifacts \
    MOODLENS_STATIC_DIR=/app/static \
    MOODLENS_RUN_CLEANUP=true

WORKDIR /app

# Dependency layer first so source edits do not reinstall the world.
COPY pyproject.toml README.md ./
COPY backend ./backend
RUN pip install -q --upgrade pip && pip install -q -e ".[serve-onnx]"

# Non-root BEFORE the artifacts land: a post-copy `chown -R /app` rewrites every
# copied byte into a second layer (measured: +740 MB on the first build).
RUN useradd --create-home --uid 10001 moodlens \
    && mkdir -p /data \
    && chown -R moodlens:moodlens /data /app

# Model artifacts last: they change far more often than the code.
COPY --chown=moodlens:moodlens training/artifacts ./training/artifacts
COPY --from=ui --chown=moodlens:moodlens /ui/dist ./static

USER moodlens

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
