"""Tests for the round-2 pack generator's selection logic.

The generator's value is in *not* reusing burnt items and in the deliberate proxy balance; both
are pure functions, so they are tested directly. The model call (`find_uncertain`) is integration
territory — it goes through `PredictorRegistry` on purpose, because measuring a parallel path is
exactly the bug D54 records.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
    sys.path.insert(0, str(REPO_ROOT))

from eval import human_study_pack_v2 as pack2  # noqa: E402


def row(text: str, labels: list[str] | None = None) -> dict:
    return {"text": text, "labels": labels or ["neutral"], "valence": 0.0, "arousal": 0.3}


def test_normalise_ignores_case_and_whitespace() -> None:
    assert pack2.normalise("  Nice!!  IT works\n") == pack2.normalise("nice!! it works")


def test_candidates_never_reuse_round_one_texts() -> None:
    rows = [row("Ah, a classy man"), row("nice!! I'll try this one"), row("brand new text")]
    excluded = {pack2.normalise("Ah, a classy man"), pack2.normalise("nice!! I'll try this one")}
    candidates = pack2.sample_candidates(rows, __import__("random").Random(1), excluded, want=10)
    texts = {pack2.normalise(item["text"]) for item in candidates}
    assert texts == {pack2.normalise("brand new text")}


def test_sample_respects_the_want_limit_and_dedupes() -> None:
    rows = [row(f"text number {index}") for index in range(20)] + [row("text number 0")]
    candidates = pack2.sample_candidates(rows, __import__("random").Random(1), set(), want=5)
    assert len(candidates) == 5
    assert len({item["text"] for item in candidates}) == 5


def test_selection_balances_proxy_strata_and_keeps_abstentions() -> None:
    candidates = [row(f"ok {index}") for index in range(20)] + [
        row(f"suspect {index}") for index in range(10)
    ]
    verdicts = {pack2.normalise(item["text"]): "ok" for item in candidates[:20]}
    verdicts.update({pack2.normalise(item["text"]): "modulation_shift" for item in candidates[20:]})
    uncertain = {id(candidates[0]), id(candidates[1])}

    picked = pack2.select(candidates, verdicts, uncertain)
    assert len(picked) == pack2.TOTAL
    texts = [pack2.normalise(item["text"]) for item in picked]
    assert pack2.normalise("ok 0") in texts  # abstention kept
    suspects = sum(1 for text in texts if text.startswith("suspect"))
    assert 8 <= suspects <= 12, suspects  # ~a third, as designed
    assert len(set(texts)) == len(texts)


def test_selection_is_deterministic() -> None:
    candidates = [row(f"ok {index}") for index in range(20)] + [
        row(f"suspect {index}") for index in range(10)
    ]
    verdicts = {pack2.normalise(item["text"]): "ok" for item in candidates[:20]}
    verdicts.update({pack2.normalise(item["text"]): "modulation_shift" for item in candidates[20:]})
    first = [item["text"] for item in pack2.select(candidates, verdicts, set())]
    second = [item["text"] for item in pack2.select(candidates, verdicts, set())]
    assert first == second
