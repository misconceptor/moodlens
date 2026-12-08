"""Tests for the OOD embedding probe's reproducibility.

The experiment itself needs 311 MB of artifacts and ~2 minutes of CPU, so it stays out of
the unit suite. What *is* testable is the part that makes it a pre-registered experiment
rather than a fishing trip: the OOD families must be identical on every run, for a fixed
seed, without any dependence on the scoring results.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import ood_embedding_probe as probe  # noqa: E402

VOCAB = ["happy", "sad", "angry", "meal", "class", "nice", "terrible", "curious"]


def test_families_are_deterministic_for_a_fixed_seed() -> None:
    first = probe.build_families(random.Random(11), VOCAB)
    second = probe.build_families(random.Random(11), VOCAB)
    assert first == second


def test_every_family_is_the_declared_size_and_non_empty() -> None:
    families = probe.build_families(random.Random(11), VOCAB)
    assert set(families) == {"gibberish", "foreign", "code", "structured", "word_salad"}
    for name, items in families.items():
        assert len(items) == probe.PER_FAMILY, name
        assert all(item.strip() for item in items), name


def test_word_salad_uses_only_in_domain_words() -> None:
    """The hardest family by design: real vocabulary, no meaning."""
    families = probe.build_families(random.Random(11), VOCAB)
    for text in families["word_salad"]:
        assert set(text.split()) <= set(VOCAB)


def test_a_different_seed_changes_the_generated_families() -> None:
    first = probe.build_families(random.Random(11), VOCAB)
    other = probe.build_families(random.Random(12), VOCAB)
    assert first["gibberish"] != other["gibberish"]
