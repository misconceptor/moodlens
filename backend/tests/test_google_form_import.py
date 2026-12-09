"""Tests for the Google Forms bridge (spec §11 study, eval/reports/human_study.md).

The form is the practical way to collect the study, and its export is a wide table. This
converter is the only thing standing between that table and the analysis, so the mapping is
tested rather than trusted: question titles -> item ids, ``да/нет`` -> booleans, blanks ->
skips, and one row per respondent -> one sheet per rater.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import google_form_import as form  # noqa: E402

PACK_HEADER = ["item_id", "text", "expected_labels", "model_top1", "top1_prob", "model_state"]


def write_pack(path: Path, items: list[tuple[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PACK_HEADER)
        for item_id, text in items:
            writer.writerow([item_id, text, "joy", "joy", 0.9, "confident"])
    return path


def write_export(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture()
def pack(tmp_path: Path) -> Path:
    return write_pack(tmp_path / "pack.csv", [("1", "first text"), ("2", "second text")])


def test_question_titles_map_to_item_ids() -> None:
    header = ["Timestamp", "1. first text", "2) second text", "Item 3: third", "Email"]
    assert form.item_columns(header) == {"1": 1, "2": 2, "3": 3}


def test_metadata_columns_are_not_answers() -> None:
    header = ["Отметка времени", "Score", "1. text"]
    assert form.item_columns(header) == {"1": 2}


def test_no_question_columns_is_an_error() -> None:
    with pytest.raises(ValueError, match="no question columns"):
        form.item_columns(["Timestamp", "Email"])


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Yes", True),
        ("y", True),
        ("TRUE", True),
        ("да", True),
        ("Да", True),
        ("No", False),
        ("n", False),
        ("нет", False),
        ("", None),
        ("   ", None),
    ],
)
def test_answer_tokens(raw: str, expected: bool | None) -> None:
    assert form.answer_to_bool(raw) is expected


def test_a_typo_is_an_error_not_a_guess() -> None:
    with pytest.raises(ValueError, match="unrecognised answer"):
        form.answer_to_bool("maybe")


def test_convert_writes_one_sheet_per_respondent(pack: Path, tmp_path: Path) -> None:
    export = write_export(
        tmp_path / "form.csv",
        ["Timestamp", "1. first text", "2. second text"],
        [["2026-12-08", "Yes", "No"], ["2026-12-09", "да", "да"]],
    )
    out = tmp_path / "form"
    written = form.convert(export, out, pack_path=pack)

    assert [row["sheet"] for row in written] == ["rater01.csv", "rater02.csv"]
    first = (out / "rater01.csv").read_text(encoding="utf-8").splitlines()
    assert first[0] == "item_id,text,rater_yes_no,notes"
    assert first[1].startswith("1,first text,y,")
    assert first[2].startswith("2,second text,n,")
    second = (out / "rater02.csv").read_text(encoding="utf-8")
    assert ",y," in second.splitlines()[1] and ",y," in second.splitlines()[2]


def test_a_blank_cell_becomes_a_skip(pack: Path, tmp_path: Path) -> None:
    export = write_export(
        tmp_path / "form.csv",
        ["Timestamp", "1. first text", "2. second text"],
        [["2026-12-08", "Yes", ""]],
    )
    written = form.convert(export, tmp_path / "out", pack_path=pack)
    assert written[0]["answered"] == 1
    rows = (tmp_path / "out" / "rater01.csv").read_text(encoding="utf-8").splitlines()
    assert rows[2].endswith(",")  # item 2 unanswered, not "n"


def test_the_annotator_row_is_split_out(pack: Path, tmp_path: Path) -> None:
    export = write_export(
        tmp_path / "form.csv",
        ["Your code", "1. first text", "2. second text"],
        [["rater-alice", "Yes", "No"], ["ANNOTATOR-bob", "No", "No"]],
    )
    written = form.convert(
        export,
        tmp_path / "out",
        pack_path=pack,
        annotator_code="annotator",
        id_column="Your code",
    )
    assert [row["sheet"] for row in written] == ["rater01.csv", "annotator.csv"]
    assert written[1]["is_annotator"] is True
    header = (tmp_path / "out" / "annotator.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "item_id,text,annotator_yes_no,notes"


def test_a_missing_item_column_is_an_error(pack: Path, tmp_path: Path) -> None:
    export = write_export(
        tmp_path / "form.csv",
        ["Timestamp", "1. first text"],
        [["2026-12-08", "Yes"]],
    )
    with pytest.raises(ValueError, match="no question column for item"):
        form.convert(export, tmp_path / "out", pack_path=pack)


def test_emit_questions_round_trips_through_the_parser(pack: Path, tmp_path: Path) -> None:
    target = tmp_path / "questions.txt"
    assert form.emit_questions(pack, target) == 2
    titles = [
        line
        for line in target.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert titles == ["1. first text", "2. second text"]
    assert form.item_columns(titles) == {"1": 0, "2": 1}


def test_cli_behaviour(pack: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert form.main(["--pack", str(pack), "--emit-questions", str(tmp_path / "q.txt")]) == 0
    assert "wrote 2 question titles" in capsys.readouterr().out

    assert form.main(["--pack", str(pack)]) == 2

    bad = write_export(
        tmp_path / "bad.csv",
        ["1. first text", "2. second text"],
        [["yes", "maybe"]],
    )
    assert form.main(["--pack", str(pack), "--input", str(bad), "--out", str(tmp_path / "o")]) == 1
    assert "unrecognised answer" in capsys.readouterr().out
