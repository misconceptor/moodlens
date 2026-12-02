"""FastAPI application factory.

Boot order matters here: mappings are validated first (a bad YAML is a broken
release and must stop the process), then the predictor is chosen (ONNX or
lexicon, never fatal), then the database is created, then the retention task
starts. Nothing in the boot path can leave the app half-initialised.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import analyze, feedback, meta
from .config import Settings, get_settings
from .state import Container

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s"
)
logger = logging.getLogger("moodlens")

DESCRIPTION = """
Paste text, watch a face feel it.

Emotion estimates from text, an emoji, and a continuously animated SVG face.
Multilabel over 27 GoEmotions emotions + neutral, with valence/arousal and a
calibrated abstention state. **Estimated from text — not a measurement of a
person's feelings and not a diagnosis.**
"""


async def _cleanup_loop(container: Container) -> None:
    """Nightly retention job (spec 8). Sleeps first: boot should not stampede."""
    settings = container.settings
    while True:
        await asyncio.sleep(settings.cleanup_interval_s)
        try:
            removed = await asyncio.to_thread(
                container.repository.cleanup_older_than, settings.retention_days
            )
            if removed:
                logger.info("retention: deleted %s predictions older than %s days",
                            removed, settings.retention_days)
        except Exception:  # pragma: no cover - maintenance must never kill the app
            logger.exception("retention job failed; will retry next interval")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = Container.create(settings)
        container.repository.init_db()
        app.state.container = container
        logger.info(
            "moodlens ready: model=%s degraded=%s mappings=%s",
            container.predictor.predictor.model_version,
            container.predictor.degraded,
            container.mappings.version,
        )

        task: asyncio.Task[None] | None = None
        if settings.run_cleanup:
            task = asyncio.create_task(_cleanup_loop(container))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
            container.shutdown()

    app = FastAPI(
        title="MoodLens",
        version="1.0.0",
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Retry-After"],
    )

    app.include_router(analyze.router)
    app.include_router(feedback.router)
    app.include_router(meta.router)

    @app.get("/", include_in_schema=False)
    def index() -> dict[str, str]:
        return {
            "app": "MoodLens",
            "docs": "/docs",
            "health": "/api/v1/health",
            "disclaimer": meta.DISCLAIMER,
        }

    return app


app = create_app()
