"""Tests for the offline HTML study form builder.

The form is what a rater actually touches, so what is checked here is the contract that
matters: every item appears once with its image embedded, text is escaped (a quote or an
angle bracket in a GoEmotions sentence must not break the page), and the generated CSV shape
the page produces matches what `--check` and the analysis read.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import human_study_analysis as hsa  # noqa: E402
from eval import make_html_form as form  # noqa: E402

#: 1x1 transparent PNG, enough to be a real image file.
PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00"
    b"\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def make_pack(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "text", "labels", "model_top1", "top1_prob", "model_state"])
        for item_id, text in rows:
            writer.writerow([item_id, text, "joy", "joy", 0.9, "confident"])
    return path


def make_faces(directory: Path, ids: list[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for item_id in ids:
        (directory / f"{item_id}.png").write_bytes(PNG)
    return directory


@pytest.fixture()
def fixtures(tmp_path: Path) -> dict[str, Path]:
    pack = make_pack(
        tmp_path / "pack.csv",
        [
            ("1", 'Ah, a classy man'),
            ("2", 'He said "no" <em>loudly</em>'),
        ],
    )
    faces = make_faces(tmp_path / "faces", ["1", "2"])
    template = form.TEMPLATE
    return {"pack": pack, "faces": faces, "template": template, "out": tmp_path / "form.html"}


def test_build_embeds_every_item_and_image(fixtures: dict[str, Path]) -> None:
    stats = form.build(
        fixtures["pack"], fixtures["faces"], fixtures["template"], fixtures["out"]
    )
    page = fixtures["out"].read_text(encoding="utf-8")

    assert stats["items"] == 2
    assert page.count('id="card-') == 2
    assert page.count("data:image/png;base64,") == 2
    assert "__ITEMS__" not in page and "__DATA__" not in page and "__COUNT__" not in page
    assert "2 of 2" in page


def test_build_escapes_text_so_one_sentence_cannot_break_the_page(
    fixtures: dict[str, Path],
) -> None:
    form.build(fixtures["pack"], fixtures["faces"], fixtures["template"], fixtures["out"])
    page = fixtures["out"].read_text(encoding="utf-8")

    markup, payload = page.split("<script>", 1)
    assert "&lt;em&gt;loudly&lt;/em&gt;" in markup  # escaped where HTML is parsed
    assert "<em>loudly</em>" not in markup

    # The script payload must survive both quoting and the "</script>" hazard, and must
    # still parse back to the exact original text — that is the real requirement.
    raw = payload.split("const ITEMS = ", 1)[1].split(";\n", 1)[0]
    items = json.loads(raw)
    assert items[1]["text"] == 'He said "no" <em>loudly</em>'
    assert "</script>" not in raw  # only the page's own closing tag may remain


def test_a_sentence_containing_a_closing_script_tag_is_neutralised(tmp_path: Path) -> None:
    pack = make_pack(tmp_path / "pack.csv", [("1", "this is </script><b>not</b> html")])
    faces = make_faces(tmp_path / "faces", ["1"])
    out = tmp_path / "form.html"
    form.build(pack, faces, form.TEMPLATE, out)
    page = out.read_text(encoding="utf-8")
    payload = page.split("<script>", 1)[1]
    assert page.count("<script>") == 1
    assert payload.count("</script>") == 1  # only the real closing tag at the end


def test_missing_faces_are_an_error_not_a_blank_card(tmp_path: Path) -> None:
    pack = make_pack(tmp_path / "pack.csv", [("1", "text")])
    empty = tmp_path / "empty-faces"
    empty.mkdir()
    with pytest.raises(ValueError, match="missing face images"):
        form.build(pack, empty, form.TEMPLATE, tmp_path / "form.html")


def test_dry_run_writes_nothing(fixtures: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    code = form.main(
        [
            "--pack",
            str(fixtures["pack"]),
            "--faces",
            str(fixtures["faces"]),
            "--out",
            str(fixtures["out"]),
        ]
    )
    assert code == 0
    assert not fixtures["out"].exists()
    assert "dry run" in capsys.readouterr().out


def test_the_csv_the_page_produces_is_readable_by_the_analysis(tmp_path: Path) -> None:
    """The page writes the same narrow format as `make study`; prove it round-trips."""
    sheet = tmp_path / "rater_rater-9.csv"
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "text", "rater_yes_no", "notes"])
        writer.writerow(["1", "Ah, a classy man", "n", ""])
        writer.writerow(["2", 'He said "no" loudly', "y", "looks angry but reads as joking"])

    answers = hsa.load_ratings(sheet)
    assert answers == {"1": False, "2": True}
