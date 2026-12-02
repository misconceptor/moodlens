"""Crisis-phrase short-circuit (spec 9, E1).

Runs *before* inference. A hit means: no emotions, no emoji, no face — just a
neutral supportive panel. The rule list lives in YAML so it can be reviewed by
someone who is not a Python programmer, and so the tests can point at it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent / "crisis_phrases.yaml"

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u00b4": "'"})
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class CrisisResource:
    region: str
    text: str


@dataclass(frozen=True)
class GuardrailHit:
    message: str
    resources: tuple[CrisisResource, ...]
    matched: tuple[str, ...]


def normalise(text: str) -> str:
    """Lowercase, fold curly apostrophes, collapse whitespace."""
    return _WHITESPACE.sub(" ", text.translate(_APOSTROPHES).lower()).strip()


class Guardrail:
    def __init__(
        self,
        message: str,
        resources: Sequence[CrisisResource],
        phrases: Sequence[str],
        patterns: Sequence[str],
    ) -> None:
        self.message = message
        self.resources = tuple(resources)
        self._phrase_patterns = [
            (phrase, re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")) for phrase in phrases
        ]
        self._regex_patterns = [(raw, re.compile(raw)) for raw in patterns]

    @classmethod
    def load(cls, path: Path | None = None) -> Guardrail:
        path = path or DEFAULT_PATH
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}

        message = data.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError(f"{path.name}: `message` must be a non-empty string")

        resources = [
            CrisisResource(region=str(item["region"]), text=str(item["text"]))
            for item in data.get("resources") or []
        ]
        phrases = [str(item) for item in data.get("phrases") or []]
        patterns = [str(item) for item in data.get("patterns") or []]
        if not phrases and not patterns:
            raise ValueError(f"{path.name}: needs at least one phrase or pattern")

        return cls(
            message=" ".join(message.split()),
            resources=resources,
            phrases=phrases,
            patterns=patterns,
        )

    def check(self, text: str) -> GuardrailHit | None:
        """Return a hit when the text contains a crisis phrase, else ``None``."""
        haystack = normalise(text)
        if not haystack:
            return None

        matched: list[str] = []
        for phrase, pattern in self._phrase_patterns:
            if pattern.search(haystack):
                matched.append(phrase)
        for raw, pattern in self._regex_patterns:
            if pattern.search(haystack):
                matched.append(raw)

        if not matched:
            return None
        return GuardrailHit(
            message=self.message,
            resources=self.resources,
            matched=tuple(dict.fromkeys(matched)),
        )
