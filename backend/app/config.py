"""Runtime settings, read once per process.

Every knob that changes behaviour is an env var with the ``MOODLENS_`` prefix so
the container and the test suite configure the app the same way.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

#: backend/app/config.py -> backend/app -> backend -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOODLENS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- model -----------------------------------------------------------
    artifacts_dir: Path = Field(default=REPO_ROOT / "training" / "artifacts")
    #: Label stamped on every response when running the transformer.
    model_version: str = "distilroberta-goemotions-v1"
    #: Label stamped when the ONNX path is unavailable. Never silently reuse the
    #: transformer's version string: the fallback is a different model.
    fallback_model_version: str = "vader-baseline-b1"
    #: Below this top probability the app abstains instead of guessing (spec 3.6).
    uncertain_threshold: float = 0.35
    #: Emotions under this probability are not offered as emoji candidates.
    emoji_min_prob: float = 0.15
    #: Character n-gram OOD flag (REPORT §8d). On by default: a confident emotion for
    #: "asdf qwer zxcv" is the one failure the calibration work could not fix, and this
    #: signal fixes it. Turn it off with MOODLENS_OOD_GUARD=false to get the old
    #: over-confident behaviour back.
    ood_guard: bool = True

    # --- storage ---------------------------------------------------------
    database_url: str = f"sqlite:///{REPO_ROOT / 'moodlens.db'}"
    retention_days: int = 30
    run_cleanup: bool = True
    cleanup_interval_s: int = 24 * 60 * 60

    #: Built SPA directory. When it exists the API serves the four pages itself, so
    #: `docker compose up` is one URL and one process; when it does not (dev, tests,
    #: API-only deploys) the app is API-only and the Vite dev server proxies instead.
    static_dir: Path | None = None

    # --- api -------------------------------------------------------------
    max_text_chars: int = 2000
    rate_limit_requests: int = 30
    rate_limit_window_s: int = 60
    #: Arc mode: sentence cap, per spec 14 (visible truncation above this).
    arc_max_sentences: int = 40
    history_limit: int = 50
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")

    @property
    def onnx_model_path(self) -> Path:
        return self.artifacts_dir / "model.onnx"

    @property
    def thresholds_path(self) -> Path:
        return self.artifacts_dir / "thresholds.json"

    @property
    def calibration_path(self) -> Path:
        return self.artifacts_dir / "calibration.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
