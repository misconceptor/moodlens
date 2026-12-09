"""Turn a Google Forms export into per-rater sheets the study analysis can read.

Google Forms is the sane way to collect the §11 study from ten people: one link, images in
the questions, no CSV round-trips through other people's spreadsheet apps. Its CSV export,
though, is *wide* — one row per respondent, one column per question — while the protocol
wants one sheet per rater in ``item_id,text,rater_yes_no,notes`` form. This converts the
former into the latter so nothing is retyped by hand.

Expected export: the first row is the header, and each question column starts with the item
number, e.g. ``1. "Ah, a classy man"``. Columns that do not start with a number (Timestamp,
Email, Score) are treated as respondent metadata, not answers.

Usage::

    python eval/google_form_import.py --input ~/Downloads/form.csv --out study/form \\
        --annotator-code annotator

Answers are matched case-insensitively and accept English and Russian tokens (``y/да``,
``n/нет``), because a form filled in by Russian speakers will come back in Russian. A blank
cell is a skip, exactly as in the manual sheets: the analysis treats it as missing, not as
"no".
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval.human_study_analysis import (  # noqa: E402
    DEFAULT_PACK,
    FALSE_TOKENS,
    TRUE_TOKENS,
    load_pack,
)

#: Question titles look like "1. text", "1) text", "Item 1: text".
QUESTION_RE = re.compile(r"^\s*(?:item\s*)?(\d{1,3})\s*[.):\-–]?\s", re.IGNORECASE)

EXTRA_TRUE = {"да", "д", "так"}
EXTRA_FALSE = {"нет", "н", "ні"}

#: Columns Google adds that are never answers.
META_COLUMNS = {"timestamp", "отметка времени", "email", "e-mail", "score", "балл", "имя"}


def answer_to_bool(raw: str) -> bool | None:
    """``"Да"`` / ``"Yes"`` -> True, ``"нет"`` -> False, blank -> None (a skip)."""
    token = raw.strip().lower().rstrip(".")
    if not token:
        return None
    if token in TRUE_TOKENS or token in EXTRA_TRUE:
        return True
    if token in FALSE_TOKENS or token in EXTRA_FALSE:
        return False
    raise ValueError(f"unrecognised answer {raw!r}: expected yes/no")


def item_columns(header: list[str]) -> dict[str, int]:
    """Map ``item_id`` -> column index for every question column."""
    mapping: dict[str, int] = {}
    for index, column in enumerate(header):
        if column.strip().lower() in META_COLUMNS:
            continue
        match = QUESTION_RE.match(column)
        if match:
            mapping[match.group(1)] = index
    if not mapping:
        raise ValueError("no question columns found: expected titles like '1. some text'")
    return mapping


def convert(
    input_path: Path,
    out_dir: Path,
    *,
    pack_path: Path = DEFAULT_PACK,
    annotator_code: str | None = None,
    id_column: str | None = None,
) -> list[dict[str, object]]:
    """Write one sheet per respondent; return a summary of what was written."""
    pack = load_pack(pack_path)
    texts: dict[str, str] = {}
    with pack_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            texts[row["item_id"].strip()] = row.get("text", "")

    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError(f"{input_path}: no responses")
    header, responses = rows[0], rows[1:]
    columns = item_columns(header)

    missing_items = sorted(set(texts) - set(columns), key=int)
    if missing_items:
        raise ValueError(f"{input_path}: no question column for item(s) {missing_items}")

    id_index = None
    if id_column:
        try:
            id_index = header.index(id_column)
        except ValueError as exc:
            raise ValueError(f"{input_path}: no column {id_column!r}") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, object]] = []
    rater_number = 1
    for response in responses:
        answers: dict[str, bool] = {}
        for item_id, index in columns.items():
            if index >= len(response):
                continue
            value = answer_to_bool(response[index])
            if value is not None:
                answers[item_id] = value

        identity = ""
        if id_index is not None and id_index < len(response):
            identity = response[id_index].strip()
        is_annotator = bool(annotator_code) and annotator_code.lower() in identity.lower()

        if is_annotator:
            name, answer_column = "annotator.csv", "annotator_yes_no"
        else:
            name, answer_column = f"rater{rater_number:02d}.csv", "rater_yes_no"
            rater_number += 1

        with (out_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item_id", "text", answer_column, "notes"])
            for item in pack:
                answer = answers.get(item.item_id)
                cell = "" if answer is None else ("y" if answer else "n")
                writer.writerow([item.item_id, texts.get(item.item_id, ""), cell, ""])

        written.append(
            {
                "sheet": name,
                "identity": identity,
                "answered": len(answers),
                "is_annotator": is_annotator,
            }
        )
    return written


def emit_questions(pack_path: Path, out_path: Path) -> int:
    """Write the question titles so the form can be built by copy-paste.

    Each title is ``<item_id>. <text>`` — exactly the format ``item_columns`` parses back
    out of the Forms export, so the form and the importer cannot drift apart.
    """
    pack = load_pack(pack_path)
    texts: dict[str, str] = {}
    with pack_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            texts[row["item_id"].strip()] = row.get("text", "")

    lines = [
        "# Paste one line per Google Forms question, in this order.",
        "# Question type: Multiple choice (Yes / No), required, image = faces/<id>.png",
        "",
    ]
    for item in pack:
        text = texts.get(item.item_id, "").replace("\n", " ").strip()
        lines.append(f"{item.item_id}. {text}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(pack)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import a Google Forms CSV export")
    parser.add_argument("--input", type=Path, default=None, help="Forms CSV export")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "study" / "form")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument(
        "--annotator-code",
        default=None,
        help="substring identifying the second annotator's row (e.g. 'annotator')",
    )
    parser.add_argument("--id-column", default=None, help="column holding the respondent id")
    parser.add_argument(
        "--emit-questions",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the 30 question titles for building the form, then exit",
    )
    args = parser.parse_args(argv)

    if args.emit_questions:
        count = emit_questions(args.pack, args.emit_questions)
        print(f"wrote {count} question titles to {args.emit_questions}")
        return 0

    if args.input is None:
        print("error: --input is required (or use --emit-questions)")
        return 2

    try:
        written = convert(
            args.input,
            args.out,
            pack_path=args.pack,
            annotator_code=args.annotator_code,
            id_column=args.id_column,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1

    annotators = [row for row in written if row["is_annotator"]]
    print(f"wrote {len(written)} sheets into {args.out}")
    for row in written:
        mark = " (annotator)" if row["is_annotator"] else ""
        print(f"  {row['sheet']}{mark}: {row['answered']} answers")
    if args.annotator_code and not annotators:
        print(
            f"warning: no row matched --annotator-code {args.annotator_code!r}; "
            "the second annotator's κ cannot be computed"
        )
    print()
    print(f"next: python eval/human_study_analysis.py --check --dir {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
