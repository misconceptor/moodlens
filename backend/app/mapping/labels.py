"""Label space, archetype collapse and mapping-config loading.

The 27 GoEmotions emotions plus ``neutral`` are the model's output space. The
7 face archetypes are the only thing the rig understands, so every emotion is
collapsed onto exactly one archetype here, in one place, instead of being
re-derived in the frontend.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

MAPPING_DIR = Path(__file__).resolve().parent

#: Official GoEmotions order (27 emotions) followed by neutral. Index == logit index.
EMOTIONS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

NUM_LABELS = len(EMOTIONS)
LABEL_INDEX: dict[str, int] = {label: i for i, label in enumerate(EMOTIONS)}

ARCHETYPES: tuple[str, ...] = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
    "neutral",
)

#: 27 -> 7. "caring" is joy-adjacent (warmth), "remorse" is sadness-adjacent,
#: "embarrassment" leans fear (withdrawal), "confusion" and "realization" are
#: surprise-adjacent because both are appraisal-change states.
EMOTION_TO_ARCHETYPE: dict[str, str] = {
    "admiration": "joy",
    "amusement": "joy",
    "anger": "anger",
    "annoyance": "anger",
    "approval": "joy",
    "caring": "joy",
    "confusion": "surprise",
    "curiosity": "surprise",
    "desire": "joy",
    "disappointment": "sadness",
    "disapproval": "anger",
    "disgust": "disgust",
    "embarrassment": "fear",
    "excitement": "joy",
    "fear": "fear",
    "gratitude": "joy",
    "grief": "sadness",
    "joy": "joy",
    "love": "joy",
    "nervousness": "fear",
    "optimism": "joy",
    "pride": "joy",
    "realization": "surprise",
    "relief": "joy",
    "remorse": "sadness",
    "sadness": "sadness",
    "surprise": "surprise",
    "neutral": "neutral",
}

#: Rig parameters the face renderer consumes. Order is part of the API contract.
RIG_PARAMS: tuple[str, ...] = (
    "brow_inner_raise",
    "brow_outer_raise",
    "brow_angle",
    "eye_open",
    "eye_squint",
    "pupil_scale",
    "mouth_corner",
    "mouth_open",
    "mouth_width",
    "lip_press",
    "cheek_raise",
    "head_tilt",
)


class MappingConfigError(ValueError):
    """Raised when a versioned YAML mapping is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class EmojiMapping:
    char: str
    name: str
    rationale: str


@dataclass(frozen=True)
class EmojiTable:
    version: str
    entries: Mapping[str, tuple[EmojiMapping, ...]]

    def for_label(self, label: str) -> tuple[EmojiMapping, ...]:
        return self.entries.get(label, self.entries["neutral"])


@dataclass(frozen=True)
class FaceTable:
    version: str
    archetypes: Mapping[str, Mapping[str, float]]


def collapse_to_archetypes(probs: Sequence[float] | Mapping[str, float]) -> dict[str, float]:
    """Collapse the 28 label probabilities onto the 7 face archetypes.

    An archetype is as present as its *strongest* label (max, not sum). The 28
    outputs are independent sigmoids that all sit around 0.2-0.45 for ordinary
    text, so summing lets a dozen weak labels outvote one confident one — and the
    face then contradicts the emotion bars. Max keeps the rig honest: "joy" is on
    the face because something in the joy family actually fired.

    Returns a dense dict over ``ARCHETYPES`` (always all 7 keys) so callers can
    blend the rig without caring which labels fired.
    """
    if isinstance(probs, Mapping):
        by_label = probs
    else:
        if len(probs) != NUM_LABELS:
            raise ValueError(f"expected {NUM_LABELS} probabilities, got {len(probs)}")
        by_label = dict(zip(EMOTIONS, probs, strict=True))

    out = {name: 0.0 for name in ARCHETYPES}
    for label, prob in by_label.items():
        archetype = EMOTION_TO_ARCHETYPE.get(label)
        if archetype is None:
            raise ValueError(f"unknown label in prediction vector: {label!r}")
        out[archetype] = max(out[archetype], float(prob))
    return out


def top_emotions(probs: Sequence[float], k: int = 5) -> list[tuple[str, float]]:
    """Ranked ``(label, prob)`` pairs, highest first, ties broken by label order."""
    if len(probs) != NUM_LABELS:
        raise ValueError(f"expected {NUM_LABELS} probabilities, got {len(probs)}")
    ranked = sorted(
        zip(EMOTIONS, probs, strict=True), key=lambda pair: (-pair[1], LABEL_INDEX[pair[0]])
    )
    return [(label, float(prob)) for label, prob in ranked[:k]]


def iter_labels() -> Iterable[str]:
    return iter(EMOTIONS)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise MappingConfigError(f"mapping file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise MappingConfigError(f"{path.name} must contain a YAML mapping at the top level")
    return data


def _require_version(data: Mapping[str, Any], filename: str) -> str:
    version = data.get("version")
    if not isinstance(version, str) or not version.strip():
        raise MappingConfigError(f"{filename} must declare a non-empty string `version`")
    return version.strip()


def _emoji_entry(raw: Any, path: Path, label: str, kind: str) -> EmojiMapping:
    if not isinstance(raw, dict):
        raise MappingConfigError(f"{path.name}: {label!r} {kind} must be a mapping")
    char = raw.get("char")
    name = raw.get("name")
    if not isinstance(char, str) or not char.strip():
        raise MappingConfigError(f"{path.name}: {label!r} {kind} needs a `char`")
    if not isinstance(name, str) or not name.strip():
        raise MappingConfigError(f"{path.name}: {label!r} {kind} needs a `name`")
    char = char.strip()
    if not is_single_emoji(char):
        raise MappingConfigError(
            f"{path.name}: {label!r} {kind} {char!r} is not a single emoji glyph"
        )
    return EmojiMapping(char=char, name=name.strip(), rationale="")


def is_single_emoji(char: str) -> bool:
    """True when ``char`` is one emoji glyph (optionally a ZWJ/skin-tone sequence).

    Deliberately permissive about ZWJ sequences (e.g. the exhale face, which is
    two base symbols joined into one glyph) but strict about not smuggling in
    plain text or two standalone emoji.
    """
    if not char or len(char) > 12:
        return False
    parts = char.split("\u200d")
    if len(parts) > 3:
        return False
    for part in parts:
        symbols = 0
        for codepoint in part:
            if unicodedata.category(codepoint) == "So":
                symbols += 1
            elif codepoint in "\ufe0f\u20e3" or "\U0001f3fb" <= codepoint <= "\U0001f3ff":  # variation selector-16, keycap
                continue
            else:
                return False
        if symbols != 1:
            return False
    return True


def load_emoji_table(path: Path | None = None) -> EmojiTable:
    """Load and validate ``emotions_to_emoji.yaml``.

    Validation is strict and happens at boot: a mapping file that is wrong is a
    broken release, not a degraded runtime.
    """
    path = path or MAPPING_DIR / "emotions_to_emoji.yaml"
    data = _read_yaml(path)
    version = _require_version(data, path.name)

    raw_entries = data.get("emotions")
    if not isinstance(raw_entries, list):
        raise MappingConfigError(f"{path.name}: `emotions` must be a list")

    entries: dict[str, tuple[EmojiMapping, ...]] = {}
    for item in raw_entries:
        if not isinstance(item, dict):
            raise MappingConfigError(f"{path.name}: every emotion entry must be a mapping")
        label = item.get("label")
        if label not in LABEL_INDEX:
            raise MappingConfigError(f"{path.name}: unknown label {label!r}")
        if label in entries:
            raise MappingConfigError(f"{path.name}: duplicate label {label!r}")

        primary = _emoji_entry(item.get("primary"), path, label, "primary")
        alternates_raw = item.get("alternates")
        if not isinstance(alternates_raw, list) or len(alternates_raw) != 2:
            raise MappingConfigError(f"{path.name}: {label!r} needs exactly 2 alternates")
        alternates = tuple(
            _emoji_entry(entry, path, label, "alternate") for entry in alternates_raw
        )

        chars = [primary.char, *(alt.char for alt in alternates)]
        if len(set(chars)) != len(chars):
            raise MappingConfigError(f"{path.name}: {label!r} repeats an emoji")

        rationale = item.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise MappingConfigError(f"{path.name}: {label!r} needs a one-line rationale")
        primary = replace(primary, rationale=" ".join(rationale.split()))
        entries[label] = (primary, *alternates)

    missing = [label for label in EMOTIONS if label not in entries]
    if missing:
        raise MappingConfigError(f"{path.name}: missing labels {missing}")

    primaries = [entries[label][0].char for label in EMOTIONS]
    if len(set(primaries)) != len(primaries):
        raise MappingConfigError(f"{path.name}: two labels share the same primary emoji")

    return EmojiTable(version=version, entries=entries)


def load_face_table(path: Path | None = None) -> FaceTable:
    """Load and validate ``emotions_to_face.yaml`` (7 archetypes x 12 rig params)."""
    path = path or MAPPING_DIR / "emotions_to_face.yaml"
    data = _read_yaml(path)
    version = _require_version(data, path.name)

    raw_archetypes = data.get("archetypes")
    if not isinstance(raw_archetypes, list):
        raise MappingConfigError(f"{path.name}: `archetypes` must be a list")

    archetypes: dict[str, dict[str, float]] = {}
    for item in raw_archetypes:
        if not isinstance(item, dict):
            raise MappingConfigError(f"{path.name}: every archetype entry must be a mapping")
        name = item.get("name")
        if name not in ARCHETYPES:
            raise MappingConfigError(f"{path.name}: unknown archetype {name!r}")
        if name in archetypes:
            raise MappingConfigError(f"{path.name}: duplicate archetype {name!r}")
        params = item.get("params")
        if not isinstance(params, dict):
            raise MappingConfigError(f"{path.name}: archetype {name!r} needs `params`")

        unknown = set(params) - set(RIG_PARAMS)
        if unknown:
            raise MappingConfigError(
                f"{path.name}: archetype {name!r} has unknown params {sorted(unknown)}"
            )

        clean: dict[str, float] = {}
        for param in RIG_PARAMS:
            if param not in params:
                raise MappingConfigError(f"{path.name}: archetype {name!r} missing {param!r}")
            value = params[param]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MappingConfigError(
                    f"{path.name}: archetype {name!r} param {param!r} must be numeric"
                )
            if not -1.0 <= float(value) <= 1.0:
                raise MappingConfigError(
                    f"{path.name}: archetype {name!r} param {param!r} outside [-1, 1]"
                )
            clean[param] = float(value)

        archetypes[name] = clean

    missing = [name for name in ARCHETYPES if name not in archetypes]
    if missing:
        raise MappingConfigError(f"{path.name}: missing archetypes {missing}")

    return FaceTable(version=version, archetypes=archetypes)


class MappingRegistry:
    """Both versioned tables, loaded once per process."""

    def __init__(self, emoji: EmojiTable, face: FaceTable) -> None:
        self.emoji = emoji
        self.face = face

    @property
    def version(self) -> str:
        """Single version string stamped on every response.

        Emoji and face tables are versioned independently in git; the response
        contract has one field, so it reports both to keep reproducibility
        possible after a partial bump.
        """
        return f"emoji:{self.emoji.version}+face:{self.face.version}"

    @classmethod
    def load(cls, mapping_dir: Path | None = None) -> MappingRegistry:
        directory = mapping_dir or MAPPING_DIR
        return cls(
            emoji=load_emoji_table(directory / "emotions_to_emoji.yaml"),
            face=load_face_table(directory / "emotions_to_face.yaml"),
        )
