"""Can the face be checked without people? Partly — and the part that can is worth having.

The human study (§8 of the report) can be re-run only with humans, and it is contaminated for
these 30 items. This script is the *automated* substitute for one specific question the study
asked: **does the rendered face land nearest to the intended emotion's expression?**

Two arms, both deterministic:

**Arm A — FACS prototypes.** Facial-expression science describes emotions as Action Unit
combinations (happiness = AU6 + AU12; anger = AU4 + AU5 + AU7 + AU23; and so on). The rig has
12 parameters that stand in for the same muscles, so the prototypes can be written as vectors
over those parameters and each archetype checked for landing nearest its own prototype. This
finds *designed* ambiguity: two archetypes whose parameter sets are neighbours will be read as
each other, no matter who looks.

**Arm B — replay the study's 30 items through the serving path.** For each item, take the real
prediction, compose the real face, and test the three complaints the raters wrote down:
smile on negative text, brows not lowered for anger/disgust, and wide eyes on low-arousal text.
That converts free-text criticism into numbers.

What this is **not**: a measurement of readability by humans. It cannot validate the face in the
way the study tried to, and it must never be reported as if it did. It is a regression gate and a
pointer at the geometry, and the report says exactly that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402
from app.mapping.face import blend_archetypes, compose_face, normalized_weights  # noqa: E402
from app.mapping.labels import MappingRegistry, collapse_to_archetypes  # noqa: E402
from app.ml.predictor import PredictorRegistry  # noqa: E402

PACK = REPO / "eval" / "reports" / "study_pack.csv"
OUT_JSON = REPO / "eval" / "reports" / "face_readability.json"
OUT_MD = REPO / "eval" / "reports" / "face_readability.md"

#: Parameters that carry expression. Head tilt, pupil size and blink rate are style, and
#: including them would let the prototypes score on things that do not convey emotion.
EXPRESSIVE = (
    "brow_inner_raise",
    "brow_outer_raise",
    "brow_angle",
    "eye_open",
    "eye_squint",
    "mouth_corner",
    "mouth_open",
    "mouth_width",
    "lip_press",
    "cheek_raise",
)

#: FACS-derived prototypes in rig coordinates. Each row says "an expression humans read as
#: this emotion looks like this", taken from the AU combinations in the facial-expression
#: literature and mapped onto the rig's sign conventions (documented in
#: ``emotions_to_face.yaml``: +mouth_corner = smile, +brow_angle = inner brow down).
PROTOTYPES: dict[str, dict[str, float]] = {
    "joy": {
        "brow_inner_raise": 0.10,
        "brow_outer_raise": 0.05,
        "brow_angle": 0.00,
        "eye_open": 0.05,
        "eye_squint": 0.50,   # AU6: cheek raiser narrows the eye
        "mouth_corner": 0.95,  # AU12: lip corner puller
        "mouth_open": 0.50,
        "mouth_width": 0.70,
        "lip_press": -0.60,
        "cheek_raise": 0.90,
    },
    "sadness": {
        "brow_inner_raise": 0.70,  # AU1
        "brow_outer_raise": -0.10,
        "brow_angle": -0.60,  # AU1+4: inner corners up = the "sad" shape
        "eye_open": -0.40,
        "eye_squint": 0.10,
        "mouth_corner": -0.85,  # AU15
        "mouth_open": -0.10,
        "mouth_width": -0.30,
        "lip_press": 0.30,
        "cheek_raise": -0.40,
    },
    "anger": {
        "brow_inner_raise": -0.70,  # AU4: brow lowerer
        "brow_outer_raise": -0.30,
        "brow_angle": 0.85,
        "eye_open": 0.30,
        "eye_squint": 0.50,  # AU7
        "mouth_corner": -0.65,
        "mouth_open": 0.20,
        "mouth_width": -0.20,
        "lip_press": 0.85,  # AU23/24: tightened lips
        "cheek_raise": -0.20,
    },
    "fear": {
        "brow_inner_raise": 0.85,  # AU1+2 raised and drawn together
        "brow_outer_raise": 0.45,
        "brow_angle": 0.20,
        "eye_open": 0.95,  # AU5
        "eye_squint": -0.30,
        "mouth_corner": -0.40,
        "mouth_open": 0.65,  # AU26
        "mouth_width": -0.60,  # AU20: lips stretched
        "lip_press": -0.20,
        "cheek_raise": -0.10,
    },
    "surprise": {
        "brow_inner_raise": 0.80,  # AU1+2, no AU4
        "brow_outer_raise": 0.80,
        "brow_angle": 0.00,
        "eye_open": 0.95,  # AU5
        "eye_squint": -0.35,
        "mouth_corner": 0.00,
        "mouth_open": 0.90,  # AU26/27: jaw drops
        "mouth_width": -0.25,
        "lip_press": -0.80,
        "cheek_raise": 0.05,
    },
    "disgust": {
        "brow_inner_raise": -0.35,  # AU4
        "brow_outer_raise": -0.45,
        "brow_angle": 0.55,
        "eye_open": -0.50,
        "eye_squint": 0.75,  # AU7
        "mouth_corner": -0.60,
        "mouth_open": 0.15,
        "mouth_width": -0.65,
        "lip_press": 0.60,
        "cheek_raise": 0.35,  # AU9: nose wrinkle
    },
    "neutral": dict.fromkeys(EXPRESSIVE, 0.0),
}


def magnitude(params: dict[str, float]) -> float:
    """How far the expression is from a flat face — what "expressive" means numerically.

    Cosine similarity is scale-invariant, so it cannot see the difference between a face
    that is *shaped* right and one that is shaped right but barely moves. The raters'
    complaint "make more expressive" is exactly that difference, so it gets its own number.
    """
    return sum(float(params[name]) ** 2 for name in EXPRESSIVE) ** 0.5


def vector(params: dict[str, float]) -> list[float]:
    return [float(params[name]) for name in EXPRESSIVE]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        # The neutral prototype has no direction; treat a flat face as closest to itself.
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


def nearest(params: dict[str, float], candidates: list[str] | None = None) -> tuple[str, float]:
    """Which prototype is this face closest to, by cosine over the expressive parameters."""
    names = candidates or list(PROTOTYPES)
    scores = {name: cosine(vector(params), vector(PROTOTYPES[name])) for name in names}
    best = max(scores, key=lambda name: scores[name])
    return best, scores[best]


def _classify(
    *,
    face_proto: str,
    blend_proto: str,
    top: str,
    top_share: float,
    expected: str,
) -> str:
    """Name the failure type instead of lumping every miss together.

    This distinction is the point: "the face reads as the wrong emotion" has three causes and
    they need three different fixes.
    """
    negative = {
        "anger",
        "annoyance",
        "disapproval",
        "disgust",
        "embarrassment",
        "fear",
        "grief",
        "nervousness",
        "remorse",
        "sadness",
        "disappointment",
    }
    if any(label in negative for label in expected.split("|")) and (
        top == "joy" or face_proto == "joy"
    ):
        # A text the annotators called negative, read as positive by the model: the face is
        # faithfully drawing a label nobody asked for.
        return "label_mismatch"
    if face_proto != blend_proto:
        # Valence/arousal modulation moved the face off the blend it came from.
        return "modulation_shift"
    if top_share >= 0.5 and blend_proto != top:
        return "blend_off_argmax"
    return "ok"


def arm_b(table, pack_path: Path) -> dict[str, object]:
    """Replay the study's items through the serving path and name each failure type."""
    import csv

    predictor = PredictorRegistry.build(Settings())
    if predictor.degraded:
        print("warning: transformer artifacts missing, arm B runs on the B1 fallback")

    rows = []
    with pack_path.open(newline="", encoding="utf-8") as handle:
        items = list(csv.DictReader(handle))

    for item in items:
        text = item["text"]
        raw = predictor.predictor.predict(text, explain=False)
        archetypes = collapse_to_archetypes(raw.probs)
        weights = normalized_weights(archetypes)
        top = max(archetypes, key=lambda name: archetypes[name])
        top_share = weights.get(top, 0.0)

        blend = blend_archetypes(archetypes, table)
        pose = compose_face(archetypes, raw.valence, raw.arousal, table)
        params = pose.params

        blend_proto, _ = nearest(blend, list(PROTOTYPES))
        face_proto, face_score = nearest(params, list(PROTOTYPES))
        kind = _classify(
            face_proto=face_proto,
            blend_proto=blend_proto,
            top=top,
            top_share=top_share,
            expected=item.get("expected_labels", ""),
        )

        rows.append(
            {
                "item_id": item["item_id"],
                "text": text[:70],
                "expected": item.get("expected_labels", ""),
                "top_archetype": top,
                "top_share": round(top_share, 3),
                "valence": round(raw.valence, 3),
                "arousal": round(raw.arousal, 3),
                "mouth_corner": params["mouth_corner"],
                "brow_angle": params["brow_angle"],
                "eye_open": params["eye_open"],
                "blend_prototype": blend_proto,
                "face_prototype": face_proto,
                "face_cosine": round(face_score, 3),
                "expressiveness": round(magnitude(params), 3),
                "kind": kind,
                "smile_on_negative": raw.valence < -0.2 and params["mouth_corner"] > 0.1,
            }
        )

    def items_of(kind: str) -> list[str]:
        return [row["item_id"] for row in rows if row["kind"] == kind]

    total = len(rows)
    ok = total - sum(1 for row in rows if row["kind"] != "ok")
    expressive = [float(row["expressiveness"]) for row in rows]
    return {
        "items": rows,
        "ok": ok,
        "total": total,
        "ok_rate": ok / total if total else 0.0,
        "mean_expressiveness": round(sum(expressive) / len(expressive), 3) if expressive else 0.0,
        "min_expressiveness": round(min(expressive), 3) if expressive else 0.0,
        "flat_faces": [row["item_id"] for row in rows if float(row["expressiveness"]) < 0.6],
        "modulation_shift": items_of("modulation_shift"),
        "blend_off_argmax": items_of("blend_off_argmax"),
        "label_mismatch": items_of("label_mismatch"),
        "smile_on_negative": [row["item_id"] for row in rows if row["smile_on_negative"]],
    }


def arm_a(table) -> dict[str, object]:
    """Each archetype as authored, checked against the FACS prototypes."""
    rows = []
    correct = 0
    for name in PROTOTYPES:
        params = table.archetypes[name]
        winner, score = nearest(params, list(PROTOTYPES))
        hit = winner == name
        correct += int(hit)
        rows.append(
            {
                "archetype": name,
                "nearest_prototype": winner,
                "cosine": round(score, 3),
                "correct": hit,
            }
        )
    # Which pairs are close enough to be confused by design?
    pairs = []
    names = list(PROTOTYPES)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            similarity = cosine(vector(PROTOTYPES[first]), vector(PROTOTYPES[second]))
            authored = cosine(vector(table.archetypes[first]), vector(table.archetypes[second]))
            pairs.append(
                {
                    "pair": f"{first}/{second}",
                    "prototype_cosine": round(similarity, 3),
                    "authored_cosine": round(authored, 3),
                }
            )
    pairs.sort(key=lambda row: -float(row["authored_cosine"]))
    return {"rows": rows, "accuracy": correct / len(PROTOTYPES), "pairs": pairs}


def render_markdown(result: dict[str, object]) -> str:
    a = result["arm_a"]
    b = result["arm_b"]
    assert isinstance(a, dict) and isinstance(b, dict)
    lines = [
        "# Face readability — automated check (no humans involved)",
        "",
        "Substitute for **one** question the human study asked: does the rendered face land",
        "nearest to the intended emotion's expression? It is not a readability measurement and",
        "must not be cited as one (REPORT §8, D53).",
        "",
        "## Arm A — archetypes vs FACS prototypes",
        "",
        f"Archetypes landing nearest their own prototype: **{float(a['accuracy']):.0%}** "
        f"({sum(1 for row in a['rows'] if row['correct'])}/{len(a['rows'])})",
        "",
        "| archetype | nearest prototype | cosine | correct |",
        "|---|---|---|---|",
    ]
    for row in a["rows"]:
        mark = "yes" if row["correct"] else "**no**"
        lines.append(
            f"| {row['archetype']} | {row['nearest_prototype']} | {row['cosine']} | {mark} |"
        )

    lines += [
        "",
        "Most confusable authored pairs (cosine over expressive parameters):",
        "",
        "| pair | authored cosine | prototype cosine |",
        "|---|---|---|",
    ]
    for row in a["pairs"][:5]:
        lines.append(f"| {row['pair']} | {row['authored_cosine']} | {row['prototype_cosine']} |")

    lines += [
        "",
        "## Arm B — the study's 30 items replayed through the serving path",
        "",
        f"Face reads as the emotion it was blended from, for a coherent label: "
        f"**{int(b['ok'])}/{int(b['total'])}** items ({float(b['ok_rate']):.0%}). "
        f"Mean expressiveness **{float(b['mean_expressiveness']):.2f}**, "
        f"{len(b['flat_faces'])} item(s) below 0.6 "
        f"({', '.join(map(str, b['flat_faces'])) or 'none'}).",
        "",
        "| failure type | what it means | items |",
        "|---|---|---|",
        "| `modulation_shift` | valence/arousal moved the face off its own blend "
        f"| {len(b['modulation_shift'])} → {', '.join(map(str, b['modulation_shift'])) or '—'} |",
        "| `blend_off_argmax` | the blend leans to a different archetype than the top label "
        f"| {len(b['blend_off_argmax'])} → {', '.join(map(str, b['blend_off_argmax'])) or '—'} |",
        "| `label_mismatch` | a text the annotators called negative was read as positive: "
        "the face is faithful to a label nobody asked for "
        f"| {len(b['label_mismatch'])} → {', '.join(map(str, b['label_mismatch'])) or '—'} |",
        f"| smile on negative valence | valence < −0.2 and mouth_corner > 0.1 "
        f"| {len(b['smile_on_negative'])} → {', '.join(map(str, b['smile_on_negative'])) or '—'} |",
        "",
        "| item | expected | top archetype | share | val | mouth | brow | eyes | blend → face | kind |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in b["items"]:
        lines.append(
            f"| {row['item_id']} | {row['expected']} | {row['top_archetype']} | {row['top_share']} "
            f"| {row['valence']} | {row['mouth_corner']} | {row['brow_angle']} | {row['eye_open']} "
            f"| {row['blend_prototype']} → {row['face_prototype']} | {row['kind']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automated face-readability check")
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--write", action="store_true", help="write the report files")
    parser.add_argument("--arm", choices=["a", "b", "both"], default="both")
    args = parser.parse_args(argv)

    table = MappingRegistry.load().face
    result: dict[str, object] = {}
    if args.arm in {"a", "both"}:
        result["arm_a"] = arm_a(table)
    if args.arm in {"b", "both"}:
        result["arm_b"] = arm_b(table, args.pack)

    if "arm_a" in result:
        a = result["arm_a"]
        assert isinstance(a, dict)
        print(f"arm A: prototype accuracy {float(a['accuracy']):.0%}")
        for row in a["rows"]:
            if not row["correct"]:
                print(f"  {row['archetype']} reads as {row['nearest_prototype']} ({row['cosine']})")
    if "arm_b" in result:
        b = result["arm_b"]
        assert isinstance(b, dict)
        print(f"arm B: coherent face {int(b['ok'])}/{int(b['total'])} ({float(b['ok_rate']):.0%})")
        for kind in ("modulation_shift", "blend_off_argmax", "label_mismatch", "smile_on_negative"):
            items = b[kind]
            assert isinstance(items, list)
            print(f"  {kind}: {len(items)} item(s) {items}")

    if args.write and len(result) == 2:
        OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(render_markdown(result), encoding="utf-8")
        print(f"wrote {OUT_MD.name} and {OUT_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
