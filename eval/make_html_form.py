"""Build a self-contained HTML form for the §11 study: text + face + Yes/No per item.

Why this exists. A Google Form needs a Google account and sends answers through Google; the
CSV sheets need a spreadsheet app. This is one file that opens in any browser on any device,
works offline, never phones home, and hands the rater back a CSV in exactly the format
`make study` produces — so `--check` and the analysis accept it without conversion.

    python eval/make_html_form.py --write     # -> study/form.html

Texts come from the study pack, faces from `study/faces/<item_id>.png` (produced by
`make faces`), and the images are embedded as data URIs so the single file is the whole
study: no hosting, no links that rot, nothing to break when it is emailed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import mimetypes
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = REPO_ROOT / "eval" / "reports" / "study_pack.csv"
FACES = REPO_ROOT / "study" / "faces"
TEMPLATE = REPO_ROOT / "eval" / "form_template.html"
DEFAULT_OUT = REPO_ROOT / "study" / "form.html"

ITEM_TEMPLATE = """<fieldset id="card-{item_id}">
  <legend>item {item_id} of {count}</legend>
  <div class="item">
    <img src="{image}" alt="Face for item {item_id}" width="120" height="132">
    <div class="body">
      <p class="quote">{text}</p>
      <div class="choices">
        <label><input type="radio" name="item-{item_id}" value="y"> Yes, it fits</label>
        <label><input type="radio" name="item-{item_id}" value="n"> No, it does not</label>
      </div>
      <input type="text" class="note" placeholder="optional note: what is odd about this face?">
    </div>
  </div>
</fieldset>
"""


def read_pack(pack_path: Path) -> list[tuple[str, str]]:
    with pack_path.open(newline="", encoding="utf-8") as handle:
        return [
            (row["item_id"].strip(), row.get("text", "").strip())
            for row in csv.DictReader(handle)
        ]


def data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build(
    pack_path: Path,
    faces_dir: Path,
    template_path: Path,
    out_path: Path,
    *,
    write: bool = True,
    code: str = "",
    require_code: bool = True,
) -> dict[str, object]:
    items = read_pack(pack_path)
    missing = [item_id for item_id, _ in items if not (faces_dir / f"{item_id}.png").is_file()]
    if missing:
        raise ValueError(
            f"missing face images for items {missing} in {faces_dir} — run `make faces` first"
        )

    rendered = [
        ITEM_TEMPLATE.format(
            item_id=item_id,
            count=len(items),
            image=data_uri(faces_dir / f"{item_id}.png"),
            text=html.escape(text),
        )
        for item_id, text in items
    ]
    # json.dumps for the script payload: it is the one place where a stray quote in a text
    # would otherwise break the page for every rater. `</` is escaped on top of that,
    # because a sentence containing "</script>" would otherwise close the block early and
    # kill the page — the failure would hit every rater who opens the file.
    payload = json.dumps([{"id": item_id, "text": text} for item_id, text in items]).replace(
        "</", "<\\/"
    )

    template = template_path.read_text(encoding="utf-8")
    page = (
        template.replace("__ITEMS__", "\n".join(rendered))
        .replace("__DATA__", payload)
        .replace("__CODE__", json.dumps(code))
        .replace("__REQUIRE_CODE__", "true" if require_code else "false")
        .replace("__COUNT__", str(len(items)))
    )
    if not require_code:
        # Remove the code field from the markup, not just from view: a hidden input that the
        # rater is never asked about is clutter that invites "where do I type the code?".
        page = re.sub(r'[ \t]*<p id="code-block">.*?</p>\n', "", page, flags=re.S)
        page = re.sub(r'[ \t]*<label for="code".*?</label>\n', "", page, flags=re.S)
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(page, encoding="utf-8")
    return {
        "items": len(items),
        "bytes": len(page.encode("utf-8")),
        "path": str(out_path),
        "code": code,
    }


def default_codes(raters: int) -> list[str]:
    """The codes to hand out: one per rater, plus the second annotator."""
    return [f"rater-{index}" for index in range(1, raters + 1)] + ["annotator"]


def build_split(
    pack_path: Path,
    faces_dir: Path,
    template_path: Path,
    out_dir: Path,
    codes: list[str],
) -> list[dict[str, object]]:
    """One pre-filled file per person, so nobody has to be told a code at all.

    The code inside the file is what names the downloaded CSV, so a rater who forgets
    everything still returns a correctly labelled sheet. `annotator` in the code is what
    the analysis and the importer use to separate the second annotator from the raters.
    """
    written = []
    for code in codes:
        safe = re.sub(r"[^a-z0-9_-]+", "_", code.lower())
        target = out_dir / f"form-{safe}.html"
        written.append(
            build(
                pack_path,
                faces_dir,
                template_path,
                target,
                write=True,
                code=code,
            )
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the offline HTML study form")
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--faces", type=Path, default=FACES)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write", action="store_true", help="actually write the file")
    parser.add_argument(
        "--no-code",
        action="store_true",
        help="no code field at all: file is stamped with the time instead",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=None,
        metavar="DIR",
        help="write one pre-filled file per code (form-rater-1.html, form-annotator.html, ...)",
    )
    parser.add_argument("--raters", type=int, default=10, help="how many rater codes in --split")
    parser.add_argument(
        "--codes",
        default=None,
        help="comma-separated codes for --split (default: rater-1..rater-N,annotator)",
    )
    args = parser.parse_args(argv)

    try:
        if args.split is not None:
            codes = (
                [code.strip() for code in args.codes.split(",") if code.strip()]
                if args.codes
                else default_codes(args.raters)
            )
            written = build_split(
                args.pack, args.faces, args.template, args.split, codes
            )
            size_kb = int(written[0]["bytes"]) / 1024 if written else 0
            print(f"wrote {len(written)} pre-filled forms ({size_kb:.0f} kB each) into {args.split}")
            for entry in written:
                print(f"  {Path(str(entry['path'])).name}: code {entry['code']!r}")
            print()
            print("hand one file per person; they answer and download, nothing to type")
            return 0

        stats = build(
            args.pack,
            args.faces,
            args.template,
            args.out,
            write=args.write,
            require_code=not args.no_code,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1

    size_kb = int(stats["bytes"]) / 1024
    print(f"{stats['items']} items, {size_kb:.0f} kB self-contained -> {stats['path']}")
    if not args.write:
        print("(dry run: pass --write to keep the file)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
