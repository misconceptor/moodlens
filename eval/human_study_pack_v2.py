"""Build the round-2 human-study pack: fresh items, balanced by the automated proxy.

Why a second pack at all: ten people have seen the first 30 items, so those are burnt — any
re-use measures memory, not readability. This generator therefore

* **excludes every text from round 1** (normalised, so whitespace edits do not sneak one in);
* **searches the whole test split** for items the model genuinely abstains on, instead of a
  400-row pool that turned out to contain none;
* **pre-screens every candidate with the automated proxy** from `eval/face_readability.py`
  and balances the pack so that roughly a third are items the proxy *suspects*.

That last point is the experiment this pack exists for. Round 1 gave a κ of 0.138 and no way
to tell whether the faces were bad or the raters were reading them differently. If the
automated proxy can predict which items humans will disagree on, then the expensive human
measure can be replaced by the cheap deterministic one for future iterations — and if it
cannot, the proxy is only a regression gate and the report must say so. Either answer needs
both strata in the pack, which is why the mix is deliberate and must be reported per stratum,
never pooled.

    python eval/human_study_pack_v2.py --write
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.face import blend_archetypes, compose_face  # noqa: E402
from app.mapping.labels import (  # noqa: E402
    EMOTIONS,
    MappingRegistry,
    collapse_to_archetypes,
    load_emoji_table,
)

from eval.face_readability import (  # noqa: E402
    PROTOTYPES,
    _classify,
    nearest,
)
from eval.human_study_pack import load_test  # noqa: E402

REPORT_DIR = REPO_ROOT / "eval" / "reports"
ROUND1 = REPORT_DIR / "study_pack.csv"
SEED = 23
TOTAL = 30
#: Roughly a third of the pack should be items the proxy suspects, so the study can test
#: whether suspicion predicts human disagreement.
SUSPECT_SHARE = 1 / 3
#: Items the model abstains on, if any exist. Round 1 found none in a 400-row pool.
MAX_UNCERTAIN = 4
UNCERTAIN_THRESHOLD = 0.35


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def round1_texts() -> set[str]:
    if not ROUND1.is_file():
        raise SystemExit(f"{ROUND1} is missing — round 1's texts must be excluded")
    with ROUND1.open(newline="", encoding="utf-8") as handle:
        return {normalise(row["text"]) for row in csv.DictReader(handle)}


def proxy_verdict(text: str, predictor, table) -> str:
    """The automated readability verdict for one item (see eval/face_readability.py)."""
    raw = predictor.predictor.predict(text, explain=False)
    archetypes = collapse_to_archetypes(raw.probs)
    weights = {name: value / max(sum(archetypes.values()), 1e-9) for name, value in archetypes.items()}
    top = max(archetypes, key=lambda name: archetypes[name])
    blend = blend_archetypes(archetypes, table)
    params = compose_face(archetypes, raw.valence, raw.arousal, table).params
    blend_proto, _ = nearest(blend, list(PROTOTYPES))
    face_proto, _ = nearest(params, list(PROTOTYPES))
    return _classify(
        face_proto=face_proto,
        blend_proto=blend_proto,
        top=top,
        top_share=weights.get(top, 0.0),
        expected="",  # the classifier's own read, not the annotators': no label comparison
    )


def sample_candidates(
    rows: list[dict], rng: random.Random, excluded: set[str], *, want: int = 120
) -> list[dict]:
    """Stratify over labels, skipping anything round 1 used, and stop at ``want``."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if normalise(row["text"]) in excluded:
            continue
        for label in row["labels"]:
            by_label[label].append(row)

    chosen: list[dict] = []
    seen: set[str] = set()
    per_label = 2
    while len(chosen) < want:
        added = False
        for label in EMOTIONS:
            pool = by_label.get(label, [])
            rng.shuffle(pool)
            taken = 0
            for row in pool:
                key = normalise(row["text"])
                if key in seen:
                    continue
                chosen.append(row)
                seen.add(key)
                taken += 1
                added = True
                if taken >= per_label or len(chosen) >= want:
                    break
            if len(chosen) >= want:
                break
        if not added:
            break
        per_label += 1
    return chosen[:want]


def find_uncertain(rows: list[dict], excluded: set[str]) -> list[dict]:
    """Items the model abstains on, searched through the **serving** path.

    Two bugs found here, and the second one invalidated a claim in the report:

    * scoring the whole 5,427-row split as one batch is a 5,427×128 tensor and dies on memory
      — hence the chunking;
    * the first version of this script (and round 1's) used the ONNX + **temperature** path,
      while the API serves **isotonic** probabilities. On a 300-row sample the temperature
      path's minimum top-1 was 0.729 with 0% under the 0.35 abstention threshold, against
      6.7% on the serving path. That is why round 1 "could not find any uncertain items": it
      was measuring a different model than the one that runs. Same class of mistake as D51.
    """
    from app.config import Settings
    from app.ml.predictor import PredictorRegistry

    registry = PredictorRegistry.build(Settings())
    found = []
    for index, row in enumerate(rows, start=1):
        if normalise(row["text"]) in excluded:
            continue
        raw = registry.predictor.predict(row["text"], explain=False)
        if raw.top_prob < UNCERTAIN_THRESHOLD:
            found.append(row)
        if index % 1000 == 0:
            print(f"  scanned {index}/{len(rows)} | abstentions so far {len(found)}")
        if len(found) >= MAX_UNCERTAIN:
            break
    return found[:MAX_UNCERTAIN]


def select(candidates: list[dict], verdicts: dict[str, str], uncertain_ids: set[int]) -> list[dict]:
    """Fill the pack: the abstentions, then a deliberate mix of ok and suspect items."""
    keep_uncertain = [row for row in candidates if id(row) in uncertain_ids]
    rest = [row for row in candidates if id(row) not in uncertain_ids]
    ok = [row for row in rest if verdicts[normalise(row["text"])] == "ok"]
    suspect = [row for row in rest if verdicts[normalise(row["text"])] != "ok"]
    random.Random(SEED).shuffle(ok)
    random.Random(SEED + 1).shuffle(suspect)

    remaining = TOTAL - len(keep_uncertain)
    want_suspect = min(len(suspect), round(remaining * SUSPECT_SHARE))
    picked = keep_uncertain + suspect[:want_suspect] + ok[: remaining - want_suspect]
    if len(picked) < TOTAL:
        picked += suspect[want_suspect:][: TOTAL - len(picked)]
    # Interleave strata so item numbers do not group them (rater position bias).
    order = random.Random(SEED + 2).sample(picked, len(picked))
    return order[:TOTAL]


def write_pack(picked: list[dict], verdicts: dict[str, str], out: Path, temperature: float) -> dict[str, object]:
    from app.config import Settings
    from app.ml.predictor import PredictorRegistry

    predictor = PredictorRegistry.build(Settings())
    emoji = load_emoji_table()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    strata: dict[str, int] = defaultdict(int)
    states: dict[str, int] = defaultdict(int)
    for number, row in enumerate(picked, start=1):
        raw = predictor.predictor.predict(row["text"], explain=False)
        top_index = max(range(len(raw.probs)), key=lambda index: raw.probs[index])
        label = EMOTIONS[top_index]
        state = "uncertain" if raw.top_prob < UNCERTAIN_THRESHOLD else "confident"
        verdict = verdicts.get(normalise(row["text"]), "ok")
        states[state] += 1
        strata[verdict] += 1
        rows.append(
            {
                "item_id": number,
                "text": " ".join(row["text"].split()),
                "expected_labels": "|".join(row["labels"]),
                "model_top1": label,
                "top1_prob": round(float(raw.top_prob), 3),
                "model_state": state,
                "proxy_kind": verdict,
                "emoji": emoji.for_label(label)[0].char,
                "rater_yes_no": "",
                "annotator_yes_no": "",
                "notes": "",
            }
        )

    csv_path = out / "study_pack_v2.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    suspect = sum(count for kind, count in strata.items() if kind != "ok")
    (out / "study_pack_v2.md").write_text(
        "# Human study pack — round 2\n\n"
        f"{len(rows)} items · seed {SEED} · temperature {temperature}\n\n"
        "Generated by `eval/human_study_pack_v2.py`. Protocol: `human_study.md`.\n\n"
        "## What is different from round 1\n\n"
        "1. **No text is reused.** Every item is checked against round 1's 30 texts "
        "(normalised), because ten people have seen those and re-use would measure memory.\n"
        "2. **Abstentions were searched across the whole 5,427-row test split**, not a "
        "400-row pool. Round 1 found none and therefore could not test the abstention face.\n"
        "3. **The pack is deliberately balanced by the automated proxy** "
        f"(`eval/face_readability.py`): {strata.get('ok', 0)} items the proxy calls coherent, "
        f"{suspect} it suspects.\n\n"
        "Point 3 is the experiment. Round 1 measured κ = 0.138 and could not say whether the "
        "faces were bad or the raters read them differently. If proxy-suspect items attract "
        "more human disagreement than proxy-ok items, the cheap deterministic check can stand "
        "in for another human round; if they do not, the proxy is only a regression gate.\n\n"
        "**Report per stratum, never pooled.** A pooled endorsement number would average two "
        "deliberately different samples and mean nothing.\n\n"
        "## What raters see\n\n"
        "The **text** and the **face** only, one yes/no question: *does this face express the "
        "emotion the text conveys?*\n\n"
        "**Do not show raters `expected_labels`, `model_top1`, `model_state` or `proxy_kind`.**\n",
        encoding="utf-8",
    )
    return {"path": str(csv_path), "states": dict(states), "strata": dict(strata)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the round-2 study pack")
    parser.add_argument("--artifacts", type=Path, default=REPO_ROOT / "training" / "artifacts")
    parser.add_argument("--out", type=Path, default=REPORT_DIR)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    from app.config import Settings
    from app.ml.predictor import PredictorRegistry

    excluded = round1_texts()
    rows = load_test()
    rng = random.Random(SEED)
    candidates = sample_candidates(rows, rng, excluded)
    print(f"round 1 texts excluded: {len(excluded)} | candidates: {len(candidates)}")

    uncertain = find_uncertain(rows, excluded)
    print(f"abstentions found across the full split: {len(uncertain)}")
    candidates.extend(uncertain)

    predictor = PredictorRegistry.build(Settings())
    table = MappingRegistry.load().face
    verdicts = {
        normalise(row["text"]): proxy_verdict(row["text"], predictor, table) for row in candidates
    }

    picked = select(candidates, verdicts, {id(row) for row in uncertain})
    overlap = sum(1 for row in picked if normalise(row["text"]) in excluded)
    print(f"picked {len(picked)} items | overlap with round 1: {overlap}")

    if args.write:
        stats = write_pack(picked, verdicts, args.out, 1.0)
        print(f"wrote {stats['path']}")
        print(f"  states: {stats['states']}")
        print(f"  proxy strata: {stats['strata']}")
    else:
        print("(dry run: pass --write)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
