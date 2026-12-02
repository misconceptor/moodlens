"""W2 pipeline tests: GoEmotions parsing, dataset stats, shared metrics.

None of these need the 7 MB corpus — they build synthetic files. The numbers in
``eval/reports/baselines.md`` come from the real split, produced by hand, and are
reproducible with the three commands printed in that report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402

from training import prepare_data  # noqa: E402

ORDER = list(EMOTIONS)
APPROVAL = ORDER.index("approval")
SADNESS = ORDER.index("sadness")
NEUTRAL = ORDER.index("neutral")


def test_parses_preaggregated_layout(tmp_path: Path) -> None:
    """``text \\t label_ids \\t comment_id`` — what data/{split}.tsv actually is."""
    path = tmp_path / "dev.tsv"
    path.write_text(
        f"hello there\t{APPROVAL},{NEUTRAL}\tabc123\n"
        f"bye now\t{SADNESS}\tdef456\n"
        "no labels here\t\tghi789\n",
        encoding="utf-8",
    )
    rows = prepare_data.read_tsv_split(path, ORDER, min_agreement=2)
    assert [row["text"] for row in rows] == ["hello there", "bye now"]
    assert rows[0]["labels"] == ["approval", "neutral"]
    assert rows[1]["labels"] == ["sadness"]


def test_parses_per_rater_layout(tmp_path: Path) -> None:
    """``text \\t id \\t rater \\t rater \\t rater`` needs agreement counting."""
    path = tmp_path / "raw.tsv"
    path.write_text(
        f"nice one\tabcdefg\t{APPROVAL},{NEUTRAL}\t{APPROVAL}\t\n"
        f"hmm\tabcdefh\t{SADNESS}\t{NEUTRAL}\t{NEUTRAL}\n",
        encoding="utf-8",
    )
    rows = prepare_data.read_tsv_split(path, ORDER, min_agreement=2)
    assert rows[0]["labels"] == ["approval"]  # 2 votes beat 1
    assert rows[1]["labels"] == ["neutral"]  # sadness got a single vote


def test_min_agreement_one_keeps_singletons(tmp_path: Path) -> None:
    path = tmp_path / "raw.tsv"
    path.write_text(
        f"x\tabcdeff\t{SADNESS}\t{NEUTRAL}\t\n",
        encoding="utf-8",
    )
    rows = prepare_data.read_tsv_split(path, ORDER, min_agreement=1)
    # labels come back sorted by name, not by the id order in the file
    assert rows[0]["labels"] == sorted([EMOTIONS[SADNESS], EMOTIONS[NEUTRAL]])


def test_out_of_range_label_id_is_a_hard_error(tmp_path: Path) -> None:
    path = tmp_path / "dev.tsv"
    path.write_text("text\t99\tabc123\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="out of range"):
        prepare_data.read_tsv_split(path, ORDER, min_agreement=2)


def test_weak_vad_uses_the_lexicon_when_present() -> None:
    lexicon = {"happy": (0.9, 0.7), "awful": (-0.8, 0.6)}
    valence, arousal, source = prepare_data.weak_vad(
        "a happy day, nothing awful", ["joy"], lexicon
    )
    assert source == "nrc-vad"
    assert valence == pytest.approx(0.05, abs=0.01)
    assert arousal == pytest.approx(0.65, abs=0.01)


def test_weak_vad_falls_back_to_emotion_priors() -> None:
    valence, arousal, source = prepare_data.weak_vad("whatever", ["joy", "love"], None)
    assert source == "emotion-prior"
    assert valence > 0.8
    assert 0.0 <= arousal <= 1.0


def test_stats_counts_and_pos_weight() -> None:
    per_split = {
        "train": [
            {"text": "a", "labels": ["joy"], "vad_source": "emotion-prior"},
            {"text": "b", "labels": ["joy", "love"], "vad_source": "emotion-prior"},
            {"text": "c", "labels": [], "vad_source": "emotion-prior"},
            {"text": "d", "labels": [], "vad_source": "emotion-prior"},
        ],
        "dev": [],
        "test": [],
    }
    stats = prepare_data.build_stats(per_split, ORDER)
    assert stats["train_label_counts"]["joy"] == 2
    assert stats["train_label_counts"]["anger"] == 0
    # 4 examples, 2 positives -> (4-2)/2 = 1.0
    assert stats["pos_weight"]["joy"] == pytest.approx(1.0)
    # a label that never fires must not produce a division-by-zero weight
    assert stats["pos_weight"]["anger"] == 1.0
    assert stats["splits"]["train"] == 4
    assert stats["examples_per_label_avg"] == pytest.approx(0.75)
