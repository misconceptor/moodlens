"""Analysis for the §11 human study: agreement, κ, and the honest verdict.

Written **before** any responses exist (D48). That ordering is the whole point: a
statistic chosen after seeing the data is a statistic chosen to flatter it, and the
protocol in ``reports/human_study.md`` promises the analysis cannot be tuned.

What it computes, per the protocol:

* per-item endorsement rate (fraction of raters answering *yes*), reported per item —
  an average of 0.7 that hides five items at 0.0 is a different result;
* Cohen's κ pairwise between every pair of raters, plus κ between the second annotator
  and each rater. Reliability is reported whether or not it clears 0.5;
* the split by model state (``confident`` vs ``uncertain``), which is the one claim the
  abstention face actually makes;
* a failure audit: every item nobody endorsed.

Usage::

    python eval/human_study_analysis.py --make-templates study/ --raters 10
    python eval/human_study_analysis.py --pack eval/reports/study_pack.csv \\
        --rater study/rater01.csv ... --second-annotator study/annotator.csv --write

No responses yet? Then there is nothing to analyse and the script says so instead of
producing a zero.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = REPO_ROOT / "eval" / "reports" / "study_pack.csv"
DEFAULT_REPORT = REPO_ROOT / "eval" / "reports" / "human_study_results.md"

#: The protocol's threshold for "the task itself is measurable" (spec §11).
KAPPA_TARGET = 0.5
#: The protocol asks for ten raters; fewer is reported, not hidden.
PROTOCOL_RATERS = 10

TRUE_TOKENS = {"y", "yes", "true", "1", "t"}
FALSE_TOKENS = {"n", "no", "false", "0", "f"}


@dataclass(frozen=True)
class PackItem:
    item_id: str
    model_top1: str
    top1_prob: float
    model_state: str
    expected_labels: str


def load_pack(path: Path) -> list[PackItem]:
    """Read the study pack: what the model said, used only for scoring."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: empty pack")
    items = []
    for row in rows:
        try:
            prob = float(row.get("top1_prob") or "nan")
        except ValueError:
            prob = math.nan
        items.append(
            PackItem(
                item_id=str(row["item_id"]).strip(),
                model_top1=str(row.get("model_top1", "")).strip(),
                top1_prob=prob,
                model_state=str(row.get("model_state", "")).strip() or "unknown",
                expected_labels=str(row.get("expected_labels", "")).strip(),
            )
        )
    ids = [item.item_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item_id")
    return items


def load_ratings(path: Path, *, column: str | None = None) -> dict[str, bool]:
    """Read one rater's answered pack.

    Accepts ``y/n``, ``yes/no``, ``true/false``, ``1/0``. Blank cells are *skips* and are
    dropped — a skipped item is not a "no", and conflating the two would inflate
    agreement. Anything else is a hard error: a typo must not become a silent opinion.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if column is None:
        for candidate in ("rater_yes_no", "annotator_yes_no", "answer", "yes_no"):
            if candidate in fieldnames:
                column = candidate
                break
    if column is None or column not in fieldnames:
        raise ValueError(f"{path}: no answer column among {fieldnames}")

    answers: dict[str, bool] = {}
    for line, row in enumerate(rows, start=2):
        item_id = str(row.get("item_id", "")).strip()
        raw = str(row.get(column, "") or "").strip().lower()
        if not item_id:
            raise ValueError(f"{path}:{line}: missing item_id")
        if not raw:
            continue
        if raw in TRUE_TOKENS:
            answers[item_id] = True
        elif raw in FALSE_TOKENS:
            answers[item_id] = False
        else:
            raise ValueError(f"{path}:{line}: {raw!r} is not yes/no for item {item_id}")
    return answers


def cohen_kappa(first: list[bool], second: list[bool]) -> float:
    """Cohen's κ for two binary raters sharing every item.

    The degenerate case is handled explicitly rather than left to a library default:
    when both raters are constant, chance agreement is 1 and κ is 0/0. We report 1.0 if
    they agree on that constant and 0.0 if they do not, and the report says so in a
    footnote — silently returning 0.0 there would call perfect agreement a failure.
    """
    if len(first) != len(second) or not first:
        raise ValueError("kappa needs two equal, non-empty sequences")
    n = len(first)
    agree = sum(1 for a, b in zip(first, second, strict=True) if a == b)
    p_observed = agree / n
    p_first_true = sum(first) / n
    p_second_true = sum(second) / n
    p_expected = p_first_true * p_second_true + (1 - p_first_true) * (1 - p_second_true)
    if math.isclose(p_expected, 1.0):
        return 1.0 if math.isclose(p_observed, 1.0) else 0.0
    return (p_observed - p_expected) / (1 - p_expected)


def pairwise_kappas(raters: dict[str, dict[str, bool]]) -> list[dict[str, object]]:
    """κ for every rater pair, over the items both of them answered."""
    out: list[dict[str, object]] = []
    for a, b in itertools.combinations(sorted(raters), 2):
        shared = sorted(set(raters[a]) & set(raters[b]))
        if len(shared) < 2:
            continue
        kappa = cohen_kappa([raters[a][i] for i in shared], [raters[b][i] for i in shared])
        out.append({"a": a, "b": b, "n": len(shared), "kappa": kappa})
    return out


def summarise(
    pack: list[PackItem],
    raters: dict[str, dict[str, bool]],
    second_annotator: dict[str, bool] | None = None,
) -> dict[str, object]:
    """Everything the report needs, computed once, in one place."""
    by_item: list[dict[str, object]] = []
    for item in pack:
        answers = [raters[name][item.item_id] for name in raters if item.item_id in raters[name]]
        yes = sum(1 for answer in answers if answer)
        by_item.append(
            {
                "item_id": item.item_id,
                "model_top1": item.model_top1,
                "top1_prob": item.top1_prob,
                "model_state": item.model_state,
                "expected_labels": item.expected_labels,
                "n": len(answers),
                "yes": yes,
                "rate": (yes / len(answers)) if answers else None,
            }
        )

    rates = [float(row["rate"]) for row in by_item if row["rate"] is not None]
    overall = statistics.fmean(rates) if rates else None

    states: dict[str, list[float]] = {}
    for row in by_item:
        if row["rate"] is not None:
            states.setdefault(str(row["model_state"]), []).append(float(row["rate"]))
    by_state = {
        state: {"items": len(values), "mean_rate": statistics.fmean(values)}
        for state, values in sorted(states.items())
    }

    pairs = pairwise_kappas(raters)
    kappas = [float(pair["kappa"]) for pair in pairs]
    annotator_kappas: list[dict[str, object]] = []
    if second_annotator:
        for name, answers in sorted(raters.items()):
            shared = sorted(set(answers) & set(second_annotator))
            if len(shared) < 2:
                continue
            annotator_kappas.append(
                {
                    "rater": name,
                    "n": len(shared),
                    "kappa": cohen_kappa(
                        [answers[i] for i in shared],
                        [second_annotator[i] for i in shared],
                    ),
                }
            )

    # Descriptive only: does the face read better where the model was sure?
    prob_split = None
    known = [row for row in by_item if row["rate"] is not None and not math.isnan(float(row["top1_prob"]))]
    if len(known) >= 4:
        median = statistics.median([float(row["top1_prob"]) for row in known])
        low = [float(row["rate"]) for row in known if float(row["top1_prob"]) <= median]
        high = [float(row["rate"]) for row in known if float(row["top1_prob"]) > median]
        if low and high:
            prob_split = {
                "median_prob": median,
                "below": {"items": len(low), "mean_rate": statistics.fmean(low)},
                "above": {"items": len(high), "mean_rate": statistics.fmean(high)},
            }

    mean_kappa = statistics.fmean(kappas) if kappas else None
    return {
        "n_items_requested": len(pack),
        "n_items_rated": len(rates),
        "n_raters": len(raters),
        "protocol_raters": PROTOCOL_RATERS,
        "kappa_target": KAPPA_TARGET,
        "overall_rate": overall,
        "by_state": by_state,
        "reliability": {
            "mean_pairwise_kappa": mean_kappa,
            "min_pairwise_kappa": min(kappas) if kappas else None,
            "pairs": pairs,
            "annotator": annotator_kappas,
            "mean_annotator_kappa": (
                statistics.fmean([float(row["kappa"]) for row in annotator_kappas])
                if annotator_kappas
                else None
            ),
            "reliable": mean_kappa is not None and mean_kappa >= KAPPA_TARGET,
        },
        "prob_split": prob_split,
        "items": by_item,
        "nobody_endorsed": [row["item_id"] for row in by_item if row["yes"] == 0 and row["n"] > 0],
        "everybody_endorsed": [
            row["item_id"] for row in by_item if row["rate"] == 1.0 and row["n"] > 0
        ],
    }


def render_markdown(summary: dict[str, object], *, raters_note: str = "") -> str:
    """Markdown report. Every number is printed whatever its value."""
    n_raters = int(summary["n_raters"])  # type: ignore[arg-type]
    n_items = int(summary["n_items_rated"])  # type: ignore[arg-type]
    sources = [str(path) for path in summary.get("sources", [])]  # type: ignore[union-attr]
    second = summary.get("second_annotator") or "none"
    overall = summary["overall_rate"]
    reliability = summary["reliability"]
    assert isinstance(reliability, dict)

    lines = ["# Human study — results (§11)", ""]
    if overall is None:
        return "\n".join(lines + ["No answered items were found, so there is nothing to report.", ""])

    mean_kappa = reliability["mean_pairwise_kappa"]
    lines += [
        f"**{n_raters} raters × {n_items} items.** Overall endorsement — the share of",
        f"rater/item pairs answering *yes* — is **{float(overall):.3f}**.",
        "",
    ]
    if n_raters < PROTOCOL_RATERS:
        lines += [
            f"> Caveat: the protocol asks for {PROTOCOL_RATERS} raters; this is n = {n_raters}.",
            "",
        ]
    if raters_note:
        lines += [f"> {raters_note}", ""]

    lines += ["## Reliability first", ""]
    if mean_kappa is None:
        lines += [
            "No pair of raters overlaps on ≥ 2 items, so κ cannot be computed. Without it the",
            "endorsement numbers below are descriptive only: we cannot separate *the face is",
            "ambiguous* from *raters read it differently*.",
            "",
        ]
    else:
        verdict = (
            "clears the protocol's 0.5 bar, so the task is measurable"
            if reliability["reliable"]
            else "**fails the protocol's 0.5 bar** — raters disagree about what the face "
            "shows, so no endorsement number below can be read as ground truth"
        )
        lines.append(
            f"- mean pairwise Cohen's κ: **{float(mean_kappa):.3f}** "
            f"(min {float(reliability['min_pairwise_kappa']):.3f}) over "
            f"{len(reliability['pairs'])} rater pairs — {verdict}"
        )
        annotator = reliability["annotator"]
        if annotator:
            lines.append(
                f"- second annotator vs the {len(annotator)} raters: mean κ "
                f"**{float(reliability['mean_annotator_kappa']):.3f}**"
            )
        else:
            lines.append(
                "- no second annotator was supplied, so the protocol's κ cannot be computed; "
                "the pairwise number above is a substitute and is not the same statistic"
            )
        lines += [
            "",
            "*Degenerate case, stated rather than hidden:* when both raters answer the same way",
            "on every item, chance agreement is 1 and κ is 0/0; unanimous agreement is scored as",
            "κ = 1.0 and reported as such.",
            "",
        ]

    lines += ["## By model state", "", "| state | items | mean endorsement |", "|---|---|---|"]
    by_state = summary["by_state"]
    assert isinstance(by_state, dict)
    for state, stats in by_state.items():
        assert isinstance(stats, dict)
        lines.append(f"| {state} | {stats['items']} | {float(stats['mean_rate']):.3f} |")
    if len(by_state) < 2:
        only_state = next(iter(by_state)) if by_state else "unknown"
        lines += [
            "",
            f"Every rated item is `{only_state}`: the pack contains nothing in another state, so",
            "the confident-vs-uncertain comparison **cannot be made from this study** — the",
            "abstention face gets no test here. That is a gap in the pack, not a result.",
            "",
        ]
    else:
        lines += [
            "",
            "The abstention claim is testable exactly here: `uncertain` items should be endorsed",
            "less often than `confident` ones. With a handful of `uncertain` items this is",
            "suggestive, not significant — the pack could not find many.",
            "",
        ]

    prob_split = summary["prob_split"]
    if isinstance(prob_split, dict):
        lines += [
            "## Does confidence track readability? (descriptive)",
            "",
            f"Split at the median top-1 probability ({float(prob_split['median_prob']):.3f}): "
            f"below → {float(prob_split['below']['mean_rate']):.3f} "
            f"(n = {prob_split['below']['items']}), above → "
            f"{float(prob_split['above']['mean_rate']):.3f} "
            f"(n = {prob_split['above']['items']}).",
            "",
            "Descriptive only: confounded with whatever the pack happened to contain.",
            "",
        ]

    nobody = summary["nobody_endorsed"]
    assert isinstance(nobody, list)
    lines += ["## Failure audit", ""]
    if nobody:
        lines.append(f"{len(nobody)} item(s) drew zero endorsements: {', '.join(map(str, nobody))}.")
        lines += [
            "",
            "Read the rater `notes` for these and classify the reason (wrong emotion / dead",
            "expression / uncanny / unreadable at this size). The classification is judgment,",
            "so it belongs in prose, not in a count.",
            "",
        ]
    else:
        lines += ["No item drew zero endorsements.", ""]

    lines += [
        "## Per item",
        "",
        "| item | model top-1 | state | p | yes/n | rate |",
        "|---|---|---|---|---|---|",
    ]
    items = summary["items"]
    assert isinstance(items, list)
    for row in items:
        assert isinstance(row, dict)
        rate = "—" if row["rate"] is None else f"{float(row['rate']):.2f}"
        lines.append(
            f"| {row['item_id']} | {row['model_top1']} | {row['model_state']} | "
            f"{float(row['top1_prob']):.2f} | {row['yes']}/{row['n']} | {rate} |"
        )

    lines += ["", "## What this does and does not support", ""]
    if reliability["reliable"]:
        lines.append(
            f'- It supports a statement of the form *"{float(overall):.2f} of {n_raters} raters '
            'said the face matched the text"* — scoped to this pack, this face build, these raters.'
        )
    else:
        lines.append(
            "- It does **not** support any claim about the face, because the raters did not agree"
            " with each other."
        )
    lines += [
        "- It does not measure whether the emotion itself is right — raters saw the face and the",
        "  text, not the label. That question belongs to the benchmark, not to this study.",
        "- Raters were recruited by the author; that is a convenience sample and is stated as one.",
        "",
    ]
    lines += [
        "",
        "## Provenance",
        "",
        f"- pack: `{summary.get('pack', 'unknown')}`",
        f"- sheets: {', '.join(f'`{path}`' for path in sources) if sources else 'none recorded'}",
        f"- second annotator: {second}",
        "- generated by `eval/human_study_analysis.py`, which was written and tested before",
        "  any responses existed (D48). If these numbers came from a demonstration run, the",
        "  sheet names above say so — real raters have codes, not `rater01` from a fixture.",
        "",
    ]
    return "\n".join(lines)


def _is_annotator_sheet(path: Path) -> bool:
    """True when the sheet answers in the second annotator's column.

    Detected from the header rather than the filename: the form route writes
    ``annotator.csv``, but a renamed export must still be recognised, and getting this
    wrong would count the annotator as an extra rater — inflating n and corrupting κ.
    """
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
    except OSError:
        return False
    return "annotator_yes_no" in [column.strip() for column in header]


def check_sheets(pack_path: Path, paths: list[Path]) -> list[dict[str, object]]:
    """Validate returned sheets before the analysis runs.

    Collecting ten CSVs by hand is where a study quietly loses power: one rater answers
    27 of 30 items, another types "maybe", a third returns the wrong file entirely. This
    reports completion per sheet and refuses to guess — a typo is an error here too, not a
    silent opinion.
    """
    pack = load_pack(pack_path)
    expected = {item.item_id for item in pack}
    report: list[dict[str, object]] = []
    for path in paths:
        entry: dict[str, object] = {
            "sheet": path.name,
            "path": str(path),
            "is_annotator": _is_annotator_sheet(path),
        }
        try:
            answers = load_ratings(path)
        except ValueError as exc:
            entry.update({"ok": False, "error": str(exc), "answered": 0})
            report.append(entry)
            continue
        missing = sorted(expected - set(answers))
        unknown = sorted(set(answers) - expected)
        entry.update(
            {
                "ok": not missing and not unknown and bool(answers),
                "answered": len(answers),
                "expected": len(expected),
                "missing": missing,
                "unknown": unknown,
            }
        )
        report.append(entry)
    return report


def render_check(report: list[dict[str, object]], *, pack_path: Path) -> str:
    """Human-readable completion report plus the exact command to run next."""
    lines = ["# Sheet check", ""]
    complete: list[str] = []
    annotators: list[str] = []
    for entry in report:
        name = entry["sheet"]
        label = f"{name} (annotator)" if entry.get("is_annotator") else name
        if entry.get("error"):
            lines.append(f"- **{label}** — unreadable: {entry['error']}")
        elif not entry.get("answered"):
            lines.append(f"- **{label}** — empty (0 answered)")
        elif entry["ok"]:
            lines.append(f"- {label} — complete ({entry['answered']}/{entry['expected']})")
            if entry.get("is_annotator"):
                annotators.append(str(entry["path"]))
            else:
                complete.append(str(entry["path"]))
        else:
            detail = []
            if entry.get("missing"):
                detail.append(f"{len(entry['missing'])} unanswered")
            if entry.get("unknown"):
                detail.append(f"{len(entry['unknown'])} unknown item ids")
            lines.append(
                f"- **{label}** — {entry['answered']}/{entry['expected']} answered "
                f"({', '.join(detail)})"
            )
    lines.append("")
    if complete:
        command = ["python eval/human_study_analysis.py"]
        command += [f"--rater {path}" for path in complete]
        command.append("--second-annotator " + (annotators[0] if annotators else "<missing>"))
        lines.append("Run the analysis with the complete sheets:")
        lines.append("")
        lines.append("```bash")
        lines.append(" ".join(command) + " --write")
        lines.append("```")
        lines.append("")
        if len(annotators) > 1:
            lines.append(
                f"Note: {len(annotators)} annotator sheets found; using the first. "
                "There should be exactly one."
            )
        if not annotators:
            lines.append(
                "Note: no annotator sheet yet, so the protocol's κ cannot be computed. "
                "`annotator.csv` is one extra person, answering independently."
            )
        lines.append(
            f"Pack used: `{pack_path}`. An incomplete sheet is left out rather than "
            "silently padded."
        )
    else:
        lines.append("No complete sheet yet — nothing to analyse.")
    return "\n".join(lines) + "\n"

def make_templates(pack_path: Path, out_dir: Path, raters: int) -> list[Path]:
    """Write one blank sheet per rater plus the second annotator's sheet.

    The rater sheets carry only `item_id` and `text`: the pack's `expected_labels`,
    `model_top1` and `model_state` columns must never reach a rater, so the template is
    not just a copy of the pack with one empty column.
    """
    pack = load_pack(pack_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    with pack_path.open(newline="", encoding="utf-8") as handle:
        source = {row["item_id"]: row for row in csv.DictReader(handle)}

    written: list[Path] = []
    for index in range(1, raters + 1):
        path = out_dir / f"rater{index:02d}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item_id", "text", "rater_yes_no", "notes"])
            for item in pack:
                writer.writerow([item.item_id, source[item.item_id].get("text", ""), "", ""])
        written.append(path)

    annotator = out_dir / "annotator.csv"
    with annotator.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "text", "annotator_yes_no", "notes"])
        for item in pack:
            writer.writerow([item.item_id, source[item.item_id].get("text", ""), "", ""])
    written.append(annotator)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Human study analysis (spec §11)")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--rater", type=Path, action="append", default=[], help="repeat per rater")
    parser.add_argument("--second-annotator", type=Path, default=None)
    parser.add_argument("--make-templates", type=Path, default=None, metavar="DIR")
    parser.add_argument("--check", action="store_true", help="validate returned sheets only")
    parser.add_argument("--dir", type=Path, default=None, help="folder of returned sheets")
    parser.add_argument("--raters", type=int, default=PROTOCOL_RATERS)
    parser.add_argument("--write", action="store_true", help=DEFAULT_REPORT.name)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="where --write goes")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing report (a real result must not be replaced by a rerun)",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.make_templates:
        written = make_templates(args.pack, args.make_templates, args.raters)
        print(f"wrote {len(written)} sheets into {args.make_templates}")
        return 0

    if args.check:
        paths = list(args.rater)
        if args.dir is not None:
            paths += sorted(
                path
                for path in args.dir.glob("rater*.csv")
                if path.is_file()
            )
            annotator = args.dir / "annotator.csv"
            if annotator.is_file():
                paths.append(annotator)
        if not paths:
            print(f"No sheets found. Expected rater01.csv ... in {args.dir or 'a --dir folder'}.")
            return 2
        report = check_sheets(args.pack, paths)
        text = render_check(report, pack_path=args.pack)
        print(text)
        return 0 if all(entry.get("ok") for entry in report) else 1

    if not args.rater:
        print(
            "No rater files given, so there is nothing to analyse yet.\n"
            "Start with: python eval/human_study_analysis.py --make-templates study/ --raters 10"
        )
        return 2

    pack = load_pack(args.pack)
    raters = {path.stem: load_ratings(path) for path in args.rater}
    second = load_ratings(args.second_annotator) if args.second_annotator else None
    summary = summarise(pack, raters, second)
    summary["sources"] = [str(path) for path in args.rater]
    summary["second_annotator"] = str(args.second_annotator) if args.second_annotator else None
    summary["pack"] = str(args.pack)

    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2, default=str))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if args.write:
        if args.report.exists() and not args.force:
            print(
                f"error: {args.report} already exists. Real results must not be silently "
                "replaced by a rerun or a demo — pass --force, or --report another path."
            )
            return 1
        args.report.write_text(render_markdown(summary), encoding="utf-8")
        print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
