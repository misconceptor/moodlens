"""Application container and request-scoped dependencies.

Everything expensive or stateful (mappings, predictor, DB engine, rate limiter)
is built once at startup and hung off ``app.state.container``, so routes stay
thin and tests can build a container with different settings.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response, status

from .config import Settings, get_settings
from .mapping.labels import MappingRegistry
from .ml.ood import NAME as OOD_NAME
from .ml.ood import OutOfDomainDetector
from .ml.predictor import PredictorRegistry
from .safety.guardrail import Guardrail
from .store.repo import Repository

logger = logging.getLogger(__name__)

SESSION_HEADER = "X-Session-Id"
SESSION_COOKIE = "moodlens_session"
SESSION_MAX_AGE_S = 30 * 24 * 60 * 60
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class RateLimiter:
    """Sliding-window limiter, per session id, in process memory.

    In process memory is the right call for a single-container app with no
    Redis (spec 2). It resets on restart, which is acceptable: the limit exists
    to protect the CPU, not to bill anyone.
    """

    def __init__(self, limit: int, window_s: int) -> None:
        self._limit = limit
        self._window_s = window_s
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def hit(self, key: str) -> tuple[bool, float, int]:
        """Record a hit. Returns ``(allowed, retry_after_s, remaining)``."""
        now = time.monotonic()
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            cutoff = now - self._window_s
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._limit:
                retry_after = round(bucket[0] + self._window_s - now, 2)
                return False, max(retry_after, 0.0), 0
            bucket.append(now)
            return True, 0.0, self._limit - len(bucket)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


@dataclass
class Container:
    settings: Settings
    mappings: MappingRegistry
    predictor: PredictorRegistry
    guardrail: Guardrail
    repository: Repository
    limiter: RateLimiter
    started_at: float
    ood: OutOfDomainDetector | None = None

    @classmethod
    def create(cls, settings: Settings | None = None) -> Container:
        settings = settings or get_settings()
        try:
            mappings = MappingRegistry.load()
        except Exception:
            # A bad mapping file is a broken release, not a degraded runtime.
            logger.exception("mapping configs failed validation; refusing to start")
            raise

        ood: OutOfDomainDetector | None = None
        if settings.ood_guard:
            path = settings.artifacts_dir / OOD_NAME
            try:
                ood = OutOfDomainDetector.load(path)
            except FileNotFoundError:
                # Missing artifact is not fatal: the app runs, over-confident, as before.
                # /health says so, because silence here would look like a working guard.
                logger.warning("OOD guard requested but %s is missing; flag disabled", path)
            except Exception:
                logger.exception("OOD artifact %s is unreadable; flag disabled", path)

        return cls(
            settings=settings,
            mappings=mappings,
            predictor=PredictorRegistry.build(settings),
            guardrail=Guardrail.load(),
            repository=Repository(settings.database_url),
            limiter=RateLimiter(
                limit=settings.rate_limit_requests, window_s=settings.rate_limit_window_s
            ),
            started_at=time.monotonic(),
            ood=ood,
        )

    @property
    def uptime_s(self) -> float:
        return round(time.monotonic() - self.started_at, 2)

    def shutdown(self) -> None:
        self.repository.dispose()


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - means lifespan did not run
        raise RuntimeError("application container is not initialised")
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_session_id(request: Request, response: Response) -> str:
    """Anonymous session id: header, else cookie, else freshly minted.

    Not authentication. It exists so ``/history`` can be scoped without accounts
    (spec 8) and so the rate limiter has a key.
    """
    candidate = request.headers.get(SESSION_HEADER) or request.cookies.get(SESSION_COOKIE)
    if candidate and _SESSION_RE.match(candidate):
        return candidate

    minted = str(uuid.uuid4())
    response.set_cookie(
        SESSION_COOKIE,
        minted,
        max_age=SESSION_MAX_AGE_S,
        httponly=True,
        samesite="lax",
    )
    return minted


SessionDep = Annotated[str, Depends(get_session_id)]


def enforce_rate_limit(session_id: SessionDep, container: ContainerDep) -> None:
    allowed, retry_after, _remaining = container.limiter.hit(session_id)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"rate limit exceeded: {container.settings.rate_limit_requests} "
                f"requests per {container.settings.rate_limit_window_s}s"
            ),
            headers={"Retry-After": f"{retry_after:.0f}"},
        )
