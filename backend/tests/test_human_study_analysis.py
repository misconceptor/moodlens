"""Tests for the human-study analysis (spec §11).

The script was written before any responses existed (D48), so the only thing that can be
validated now is the arithmetic: it is checked against hand-computed cases and against
scikit-learn's independent implementation of Cohen's κ. If the statistics are wrong, the
one claim the project cannot get from a test set would be wrong too.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import human_study_analysis as hsa  # noqa: E402

PACK_HEADER = ["item_id", "text", "expected_labels", "model_top1", "top1_prob", "model_state"]


def write_pack(path: Path, items: list[tuple[str, str, float, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PACK_HEADER)
        for item_id, top1, prob, state in items:
            writer.writerow([item_id, f"text {item_id}", top1, top1, prob, state])
    return path


def write_answers(path: Path, answers: dict[str, str], column: str = "rater_yes_no") -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "text", column, "notes"])
        for item_id, answer in answers.items():
            writer.writerow([item_id, f"text {item_id}", answer, ""])
    return path


def test_kappa_perfect_and_inverse_agreement() -> None:
    assert hsa.cohen_kappa([True, False] * 10, [True, False] * 10) == pytest.approx(1.0)
    # Perfectly inverted answers, balanced marginals: observed 0, expected 0.5 -> -1.
    assert hsa.cohen_kappa([True, False] * 10, [False, True] * 10) == pytest.approx(-1.0)


def test_kappa_degenerate_case_is_stated_not_defaulted() -> None:
    # Both raters constant and identical: chance agreement 1, so kappa is 0/0.
    assert hsa.cohen_kappa([True] * 5, [True] * 5) == 1.0
    # Both constant but opposite: no agreement at all.
    assert hsa.cohen_kappa([True] * 5, [False] * 5) == 0.0


@pytest.mark.parametrize("seed", [1, 7, 11])
def test_kappa_matches_sklearn(seed: int) -> None:
    """Independent implementation as the oracle; disagreement means one of them is wrong."""
    from sklearn.metrics import cohen_kappa_score

    rng = random.Random(seed)
    first = [rng.random() < 0.6 for _ in range(40)]
    second = [value if rng.random() < 0.75 else not value for value in first]
    assert hsa.cohen_kappa(first, second) == pytest.approx(
        cohen_kappa_score(first, second), abs=1e-12
    )


def test_load_ratings_treats_blanks_as_skips_and_rejects_typos(tmp_path: Path) -> None:
    answers = write_answers(tmp_path / "r.csv", {"1": "y", "2": "", "3": "NO", "4": "1"})
    assert hsa.load_ratings(answers) == {"1": True, "3": False, "4": True}

    bad = write_answers(tmp_path / "bad.csv", {"1": "maybe"})
    with pytest.raises(ValueError, match="not yes/no"):
        hsa.load_ratings(bad)


def test_summarise_computes_rates_states_and_reliability(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [
            ("1", "joy", 0.90, "confident"),
            ("2", "sadness", 0.80, "confident"),
            ("3", "anger", 0.20, "uncertain"),
            ("4", "fear", 0.15, "uncertain"),
        ],
    )
    raters = {
        "a": {"1": True, "2": True, "3": False, "4": False},
        "b": {"1": True, "2": False, "3": False, "4": False},
    }
    summary = hsa.summarise(hsa.load_pack(pack), raters)

    by_item = {row["item_id"]: row for row in summary["items"]}
    assert by_item["1"]["rate"] == 1.0
    assert by_item["2"]["rate"] == 0.5
    assert by_item["3"]["rate"] == 0.0
    assert summary["overall_rate"] == pytest.approx((1.0 + 0.5 + 0.0 + 0.0) / 4)
    assert summary["by_state"]["confident"]["mean_rate"] == pytest.approx(0.75)
    assert summary["by_state"]["uncertain"]["mean_rate"] == pytest.approx(0.0)
    assert summary["nobody_endorsed"] == ["3", "4"]
    # Agreement 3/4, marginals 2/4 each -> (0.75 - 0.5) / (1 - 0.5) = 0.5
    assert summary["reliability"]["mean_pairwise_kappa"] == pytest.approx(0.5)
    assert summary["reliability"]["reliable"] is True


def test_low_kappa_voids_the_claim_in_the_report(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [(str(i), "joy", 0.9, "confident") for i in range(1, 5)],
    )
    raters = {
        "a": {"1": True, "2": True, "3": False, "4": False},
        "b": {"1": True, "2": False, "3": True, "4": False},
    }
    summary = hsa.summarise(hsa.load_pack(pack), raters)
    assert summary["reliability"]["reliable"] is False

    report = hsa.render_markdown(summary)
    assert "fails the protocol's 0.5 bar" in report
    assert "does **not** support any claim about the face" in report


def test_single_rater_reports_no_kappa_rather_than_a_zero(tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack.csv", [("1", "joy", 0.9, "confident")])
    summary = hsa.summarise(hsa.load_pack(pack), {"a": {"1": True}})
    assert summary["reliability"]["mean_pairwise_kappa"] is None
    report = hsa.render_markdown(summary)
    assert "κ cannot be computed" in report
    assert "asks for 10 raters; this is n = 1" in report


def test_templates_hide_the_answer_key(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.90, "confident"), ("2", "anger", 0.20, "uncertain")],
    )
    written = hsa.make_templates(pack, tmp_path / "study", 2)
    assert len(written) == 3  # two raters plus the second annotator
    assert written[0].read_text(encoding="utf-8").splitlines()[0] == "item_id,text,rater_yes_no,notes"
    body = (tmp_path / "study" / "rater01.csv").read_text(encoding="utf-8")
    assert "joy" not in body and "confident" not in body
    header = (tmp_path / "study" / "annotator.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "item_id,text,annotator_yes_no,notes"


def test_check_flags_incomplete_and_broken_sheets(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.9, "confident"), ("2", "anger", 0.2, "uncertain")],
    )
    complete = write_answers(tmp_path / "rater01.csv", {"1": "y", "2": "n"})
    partial = write_answers(tmp_path / "rater02.csv", {"1": "y"})
    typo = write_answers(tmp_path / "rater03.csv", {"1": "maybe", "2": "n"})
    stranger = write_answers(tmp_path / "rater04.csv", {"1": "y", "2": "n", "99": "y"})
    empty = write_answers(tmp_path / "rater05.csv", {})

    report = hsa.check_sheets(
        pack, [complete, partial, typo, stranger, empty]
    )
    by_sheet = {entry["sheet"]: entry for entry in report}

    assert by_sheet["rater01.csv"]["ok"] is True
    assert by_sheet["rater02.csv"]["ok"] is False
    assert by_sheet["rater02.csv"]["missing"] == ["2"]
    assert "not yes/no" in str(by_sheet["rater03.csv"]["error"])
    assert by_sheet["rater04.csv"]["unknown"] == ["99"]
    assert by_sheet["rater05.csv"]["answered"] == 0


def test_check_output_names_only_the_complete_sheets(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.9, "confident"), ("2", "anger", 0.2, "uncertain")],
    )
    good = write_answers(tmp_path / "rater01.csv", {"1": "y", "2": "n"})
    short = write_answers(tmp_path / "rater02.csv", {"1": "y"})

    text = hsa.render_check(hsa.check_sheets(pack, [good, short]), pack_path=pack)
    assert "rater01.csv — complete (2/2)" in text
    assert "rater02.csv** — 1/2 answered (1 unanswered)" in text
    assert "--rater" in text and "rater01.csv" in text.split("```bash")[1]
    assert "rater02.csv" not in text.split("```bash")[1]


def test_annotator_sheet_is_not_offered_as_a_rater(tmp_path: Path) -> None:
    """The form route puts annotator.csv next to the raters; it must not become one.

    Counting the annotator as an extra rater would inflate n, and — worse — its answers
    would enter the pairwise κ that the protocol uses to judge whether the task is
    measurable at all.
    """
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.9, "confident"), ("2", "anger", 0.2, "uncertain")],
    )
    rater = write_answers(tmp_path / "rater01.csv", {"1": "y", "2": "n"})
    annotator = write_answers(tmp_path / "annotator.csv", {"1": "y", "2": "y"}, "annotator_yes_no")

    report = hsa.check_sheets(pack, [rater, annotator])
    assert [entry["is_annotator"] for entry in report] == [False, True]

    text = hsa.render_check(report, pack_path=pack)
    assert "annotator.csv (annotator) — complete" in text
    # The assertion has to be about the *command*, not the listing above it: the listing
    # mentions annotator.csv legitimately.
    command = text.split("```bash")[1].split("```")[0]
    raters_part = command.split("--second-annotator")[0]
    assert "annotator.csv" not in raters_part
    assert f"--second-annotator {annotator}" in command


def test_without_an_annotator_the_report_says_kappa_is_missing(tmp_path: Path) -> None:
    pack = write_pack(tmp_path / "pack.csv", [("1", "joy", 0.9, "confident")])
    rater = write_answers(tmp_path / "rater01.csv", {"1": "y"})
    text = hsa.render_check(hsa.check_sheets(pack, [rater]), pack_path=pack)
    assert "--second-annotator <missing>" in text
    assert "κ cannot be computed" in text


def test_check_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pack = write_pack(tmp_path / "pack.csv", [("1", "joy", 0.9, "confident")])
    folder = tmp_path / "study"
    folder.mkdir()
    write_answers(folder / "rater01.csv", {"1": "y"})
    assert hsa.main(["--pack", str(pack), "--check", "--dir", str(folder)]) == 0
    assert "complete" in capsys.readouterr().out

    write_answers(folder / "rater02.csv", {})
    capsys.readouterr()
    assert hsa.main(["--pack", str(pack), "--check", "--dir", str(folder)]) == 1


def test_no_answers_means_no_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pack = write_pack(tmp_path / "pack.csv", [("1", "joy", 0.9, "confident")])
    assert hsa.main(["--pack", str(pack)]) == 2
    assert "nothing to analyse yet" in capsys.readouterr().out


def test_a_single_state_pack_says_the_comparison_is_impossible(tmp_path: Path) -> None:
    """The real pack contains no `uncertain` items; the report must not imply otherwise."""
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.9, "confident"), ("2", "love", 0.9, "confident")],
    )
    summary = hsa.summarise(hsa.load_pack(pack), {"a": {"1": True, "2": False}})
    report = hsa.render_markdown(summary)
    assert "cannot be made from this study" in report
    assert "gap in the pack, not a result" in report
    assert "`uncertain` items should be endorsed" not in report


def test_end_to_end_with_an_annotator_writes_a_report(tmp_path: Path) -> None:
    pack = write_pack(
        tmp_path / "pack.csv",
        [("1", "joy", 0.90, "confident"), ("2", "anger", 0.20, "uncertain")],
    )
    first = write_answers(tmp_path / "rater01.csv", {"1": "y", "2": "n"})
    second = write_answers(tmp_path / "rater02.csv", {"1": "y", "2": "y"})
    annotator = write_answers(tmp_path / "ann.csv", {"1": "y", "2": "n"}, "annotator_yes_no")
    out = tmp_path / "out.json"
    assert (
        hsa.main(
            [
                "--pack",
                str(pack),
                "--rater",
                str(first),
                "--rater",
                str(second),
                "--second-annotator",
                str(annotator),
                "--json",
                str(out),
            ]
        )
        == 0
    )
    payload = out.read_text(encoding="utf-8")
    assert '"n_raters": 2' in payload
    assert '"mean_annotator_kappa"' in payload
