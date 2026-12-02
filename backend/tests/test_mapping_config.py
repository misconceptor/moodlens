"""The mapping YAMLs are data, and data gets tested (spec 4, 5)."""

from __future__ import annotations

import pytest
from app.mapping.labels import (
    ARCHETYPES,
    EMOTION_TO_ARCHETYPE,
    EMOTIONS,
    RIG_PARAMS,
    MappingConfigError,
    MappingRegistry,
    is_single_emoji,
    load_emoji_table,
    load_face_table,
)


def test_registry_loads_and_versions_are_present() -> None:
    registry = MappingRegistry.load()
    assert registry.emoji.version and registry.face.version
    assert registry.version == f"emoji:{registry.emoji.version}+face:{registry.face.version}"


def test_every_emotion_has_three_valid_emoji() -> None:
    table = load_emoji_table()
    assert set(table.entries) == set(EMOTIONS)
    for label in EMOTIONS:
        entries = table.entries[label]
        assert len(entries) == 3, f"{label} must have a primary + 2 alternates"
        chars = [entry.char for entry in entries]
        assert len(set(chars)) == 3, f"{label} repeats an emoji"
        for entry in entries:
            assert is_single_emoji(entry.char), f"{label}: {entry.char!r} is not one glyph"
            assert entry.name.strip()


def test_every_primary_is_justified() -> None:
    table = load_emoji_table()
    for label in EMOTIONS:
        rationale = table.entries[label][0].rationale
        assert rationale, f"{label} has no rationale; the mapping is unreviewable"


def test_no_two_emotions_share_a_primary() -> None:
    table = load_emoji_table()
    primaries = [table.entries[label][0].char for label in EMOTIONS]
    duplicates = {char for char in primaries if primaries.count(char) > 1}
    assert not duplicates, f"duplicate primaries: {duplicates}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("😄", True),
        ("❤️", True),  # variation selector
        ("😮‍💨", True),  # ZWJ sequence
        ("x", False),
        ("ab", False),
        ("😄😄", False),
        ("😄a", False),
    ],
)
def test_is_single_emoji(text: str, expected: bool) -> None:
    assert is_single_emoji(text) is expected


def test_face_table_covers_all_archetypes_and_params() -> None:
    table = load_face_table()
    assert set(table.archetypes) == set(ARCHETYPES)
    for name, params in table.archetypes.items():
        assert set(params) == set(RIG_PARAMS), f"{name} has the wrong parameter set"
        for param, value in params.items():
            assert -1.0 <= value <= 1.0, f"{name}.{param} = {value} outside [-1, 1]"


def test_neutral_archetype_is_actually_neutral() -> None:
    table = load_face_table()
    assert all(value == 0.0 for value in table.archetypes["neutral"].values())


def test_every_label_collapses_onto_a_known_archetype() -> None:
    assert set(EMOTION_TO_ARCHETYPE) == set(EMOTIONS)
    assert set(EMOTION_TO_ARCHETYPE.values()) <= set(ARCHETYPES)


def test_emoji_table_rejects_bad_data(tmp_path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: '1'\nemotions: []\n", encoding="utf-8")
    with pytest.raises(MappingConfigError, match="missing labels"):
        load_emoji_table(bad)


def test_mapping_error_on_missing_file(tmp_path) -> None:
    with pytest.raises(MappingConfigError, match="not found"):
        load_emoji_table(tmp_path / "nope.yaml")


def test_emoji_char_must_be_a_single_glyph(tmp_path) -> None:
    path = tmp_path / "emoji.yaml"
    entries = "".join(
        f"""
  - label: {label}
    primary: {{ char: "😄", name: "grin" }}
    alternates:
      - {{ char: "😄", name: "dup" }}
      - {{ char: "😄", name: "dup" }}
    rationale: "test"
"""
        for label in EMOTIONS
    )
    path.write_text(f"version: '1'\nemotions:{entries}", encoding="utf-8")
    with pytest.raises(MappingConfigError):
        load_emoji_table(path)
