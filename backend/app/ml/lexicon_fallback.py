"""B1 baseline: a lexicon scorer, thresholded to the 28 GoEmotions labels.

This is the *reported* VADER baseline and, at the same time, the runtime safety
net when the ONNX artifacts are missing (spec 3.5). It is deliberately dumb and
deliberately explainable: every number it returns traces back to a lexicon hit
on a specific token, which is why it can produce a real token-attribution
explanation without captum.

Honest expectation, stated up front: on GoEmotions this lands around macro-F1
0.25-0.35. It is a floor for the transformer to beat, not a competitor.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..mapping.labels import EMOTIONS, NUM_LABELS

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z']*")

#: Which lexicon is actually in use, reported by /health so a degraded demo is
#: never mistaken for the real model and a missing VADER install is visible.
try:  # pragma: no cover - one of the two branches, depending on the image
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    LEXICON_SOURCE = "vader"
except ImportError:  # pragma: no cover - only when vaderSentiment is absent
    SentimentIntensityAnalyzer = None  # type: ignore[assignment]
    LEXICON_SOURCE = "bundled"

#: Last-resort lexicon, used only when vaderSentiment is not installed. Small on
#: purpose: it exists so the process boots, not so it competes with VADER.
_BUNDLED_VALENCE: dict[str, float] = {
    "amazing": 3.1, "awesome": 3.1, "beautiful": 2.9, "best": 3.2, "brilliant": 2.8,
    "delighted": 2.9, "enjoy": 2.2, "excellent": 3.1, "excited": 2.6, "fantastic": 3.4,
    "fun": 2.3, "glad": 2.0, "good": 1.9, "great": 3.1, "happy": 2.7, "hope": 1.9,
    "impressive": 2.3, "incredible": 2.8, "kind": 2.4, "love": 3.2, "lovely": 2.8,
    "nice": 1.8, "perfect": 2.7, "pleasant": 2.3, "proud": 2.1, "relieved": 1.8,
    "thanks": 1.9, "thankful": 2.7, "wonderful": 2.7, "wow": 2.8,
    "angry": -2.3, "annoyed": -1.6, "annoying": -1.7, "awful": -2.0, "bad": -2.5,
    "boring": -1.3, "broken": -1.2, "confused": -1.3, "cruel": -2.8, "cry": -2.1,
    "depressed": -2.3, "disappointed": -1.9, "disgusting": -2.4, "fear": -2.2,
    "hate": -2.7, "hopeless": -2.4, "horrible": -2.5, "hurt": -2.4, "lonely": -2.2,
    "mad": -2.2, "miserable": -2.2, "nervous": -1.1, "pain": -2.3, "panic": -2.3,
    "poor": -2.1, "sad": -2.1, "scared": -2.2, "stress": -1.8, "terrible": -2.1,
    "tired": -1.9, "ugly": -2.3, "unhappy": -1.8, "worried": -1.2, "worse": -2.1,
    "worst": -3.1, "wrong": -2.1,
}

_NEGATORS = frozenset(
    {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot"}
)

#: Per-label cue words. Hand-set, not fitted — see the module docstring.
#: Matching is exact on the lowercased token.
CUE_LEXICON: dict[str, tuple[tuple[str, float], ...]] = {
    "admiration": (("amazing", 1.0), ("awesome", 0.9), ("impressive", 1.0), ("incredible", 0.9),
                   ("wonderful", 0.8), ("brilliant", 0.9), ("fantastic", 0.9), ("admire", 1.1),
                   ("excellent", 0.8), ("superb", 0.9), ("genius", 0.9), ("stunning", 0.9),
                   ("legend", 0.8), ("respect", 0.7)),
    "amusement": (("funny", 1.0), ("hilarious", 1.2), ("lol", 1.0), ("lmao", 1.1), ("haha", 1.0),
                  ("joke", 0.8), ("joking", 0.8), ("comedy", 0.9), ("laughing", 0.9),
                  ("amusing", 0.9), ("kidding", 0.6), ("rofl", 0.9)),
    "anger": (("angry", 1.1), ("furious", 1.2), ("rage", 1.1), ("hate", 0.9), ("mad", 0.9),
              ("pissed", 1.1), ("outrage", 1.0), ("hostile", 0.9), ("fuming", 1.1),
              ("livid", 1.1), ("goddamn", 0.7)),
    "annoyance": (("annoying", 1.1), ("irritating", 1.1), ("annoyed", 1.0), ("bother", 0.8),
                  ("nuisance", 0.9), ("frustrating", 0.9), ("ugh", 0.7), ("seriously", 0.4),
                  ("whatever", 0.4), ("sigh", 0.6)),
    "approval": (("agree", 0.9), ("approve", 1.0), ("yes", 0.6), ("correct", 0.8),
                 ("good", 0.6), ("great", 0.6), ("nice", 0.5), ("solid", 0.6),
                 ("fair", 0.6), ("valid", 0.7), ("agreed", 0.9), ("exactly", 0.6)),
    "caring": (("care", 1.0), ("caring", 1.1), ("support", 0.7), ("hug", 1.0), ("hugs", 1.0),
               ("comfort", 0.9), ("safe", 0.6), ("worried", 0.5), ("concern", 0.7),
               ("kind", 0.6), ("wellbeing", 0.9)),
    "confusion": (("confused", 1.2), ("confusing", 1.2), ("unclear", 1.0), ("huh", 0.9),
                  ("strange", 0.5), ("weird", 0.5), ("puzzling", 1.0), ("unsure", 1.0),
                  ("puzzled", 1.0), ("lost", 0.4)),
    "curiosity": (("curious", 1.1), ("wonder", 0.9), ("interesting", 0.9), ("intrigued", 1.0),
                  ("fascinating", 0.9), ("how", 0.3), ("why", 0.3), ("question", 0.6),
                  ("wondering", 1.0), ("anyone", 0.3)),
    "desire": (("want", 0.8), ("wish", 0.9), ("craving", 1.1), ("desire", 1.1), ("need", 0.5),
               ("dream", 0.6), ("crave", 1.1), ("hoping", 0.5), ("someday", 0.6)),
    "disappointment": (("disappointed", 1.2), ("disappointing", 1.2), ("letdown", 1.0),
                       ("sadly", 0.6), ("unfortunately", 0.7), ("shame", 0.7),
                       ("meh", 0.8), ("underwhelming", 1.0)),
    "disapproval": (("wrong", 0.9), ("unacceptable", 1.2), ("disagree", 1.1), ("nope", 0.7),
                    ("terrible", 0.6), ("awful", 0.6), ("bad", 0.5), ("shouldn", 0.5),
                    ("ridiculous", 0.8), ("no", 0.4)),
    "disgust": (("disgusting", 1.3), ("gross", 1.1), ("nasty", 1.1), ("revolting", 1.3),
                ("vile", 1.2), ("yuck", 1.0), ("ew", 0.9), ("sick", 0.7), ("repulsive", 1.3)),
    "embarrassment": (("embarrassed", 1.2), ("embarrassing", 1.2), ("awkward", 1.0),
                      ("cringe", 1.0), ("ashamed", 1.1), ("oops", 0.8), ("blush", 1.0),
                      ("humiliating", 1.1)),
    "excitement": (("excited", 1.2), ("exciting", 1.2), ("pumped", 1.1), ("thrilled", 1.2),
                   ("yay", 0.9), ("woohoo", 1.1), ("hype", 0.9), ("finally", 0.5),
                   ("stoked", 1.1), ("wait", 0.4)),
    "fear": (("afraid", 1.2), ("scared", 1.2), ("terrified", 1.3), ("fear", 1.1),
             ("frightened", 1.2), ("panic", 1.1), ("horror", 1.1), ("dread", 1.1),
             ("petrified", 1.2), ("nightmare", 1.0)),
    "gratitude": (("thanks", 1.1), ("thank", 1.1), ("grateful", 1.3), ("appreciate", 1.1),
                  ("appreciated", 1.2), ("thankful", 1.2), ("cheers", 0.5), ("bless", 0.8)),
    "grief": (("grief", 1.3), ("mourning", 1.3), ("funeral", 1.1), ("died", 1.0),
              ("death", 0.9), ("loss", 1.0), ("miss", 0.6), ("gone", 0.5)),
    "joy": (("happy", 1.1), ("joy", 1.2), ("glad", 1.0), ("delighted", 1.2), ("cheerful", 1.1),
            ("smile", 0.8), ("smiling", 0.8), ("yay", 0.8), ("wonderful", 0.6), ("love", 0.5)),
    "love": (("love", 1.2), ("adore", 1.2), ("beloved", 1.1), ("loving", 1.0), ("heart", 0.6),
             ("sweetheart", 1.1), ("dear", 0.7), ("darling", 1.0), ("forever", 0.6)),
    "nervousness": (("nervous", 1.3), ("anxious", 1.2), ("anxiety", 1.2), ("worried", 1.1),
                    ("uneasy", 1.1), ("stressed", 1.1), ("jittery", 1.1), ("tense", 1.0),
                    ("butterflies", 0.9)),
    "optimism": (("hopeful", 1.2), ("hope", 1.0), ("optimistic", 1.3), ("confident", 1.0),
                 ("positive", 0.9), ("hopefully", 1.0), ("better", 0.6), ("future", 0.5)),
    "pride": (("proud", 1.3), ("pride", 1.2), ("achievement", 1.0), ("accomplished", 1.1),
              ("nailed", 1.0), ("won", 0.8), ("victory", 1.0), ("succeed", 1.0),
              ("achieved", 1.1)),
    "realization": (("realized", 1.2), ("realise", 1.2), ("figured", 1.1), ("apparently", 0.8),
                    ("actually", 0.5), ("turns", 0.7), ("noticed", 0.9), ("realizing", 1.2),
                    ("oh", 0.5)),
    "relief": (("relieved", 1.3), ("relief", 1.2), ("phew", 1.1), ("finally", 0.6),
               ("praying", 0.4), ("alive", 0.5)),
    "remorse": (("sorry", 1.1), ("regret", 1.2), ("apologize", 1.2), ("apologies", 1.2),
                ("guilty", 1.1), ("forgive", 0.9), ("fault", 0.8), ("ashamed", 0.7)),
    "sadness": (("sad", 1.2), ("unhappy", 1.1), ("miserable", 1.2), ("cry", 1.0),
                ("crying", 1.1), ("lonely", 1.1), ("depressed", 1.2), ("down", 0.6),
                ("hurt", 0.8), ("loneliness", 1.1), ("tears", 1.0)),
    "surprise": (("surprised", 1.2), ("surprising", 1.2), ("unexpected", 1.1), ("wow", 0.9),
                 ("whoa", 0.9), ("shocked", 1.2), ("unbelievable", 1.0), ("sudden", 0.7),
                 ("suddenly", 0.7), ("wtf", 0.9)),
    "neutral": (("just", 0.2), ("actually", 0.1), ("basically", 0.2), ("anyway", 0.2)),
}

CUE_INDEX: dict[str, dict[str, float]] = {
    label: dict(cues) for label, cues in CUE_LEXICON.items()
}

#: Sign of a label on the valence axis. Drives the valence output and decides
#: which VADER polarity a label's probability should follow.
POLARITY: dict[str, float] = {
    "admiration": 0.80, "amusement": 0.70, "anger": -0.85, "annoyance": -0.60,
    "approval": 0.70, "caring": 0.70, "confusion": -0.15, "curiosity": 0.20,
    "desire": 0.55, "disappointment": -0.65, "disapproval": -0.55, "disgust": -0.80,
    "embarrassment": -0.40, "excitement": 0.85, "fear": -0.70, "gratitude": 0.80,
    "grief": -0.90, "joy": 0.90, "love": 0.90, "nervousness": -0.50,
    "optimism": 0.70, "pride": 0.75, "realization": 0.00, "relief": 0.60,
    "remorse": -0.60, "sadness": -0.80, "surprise": 0.05, "neutral": 0.00,
}

POSITIVE_LABELS = frozenset(label for label, p in POLARITY.items() if p >= 0.3)
NEGATIVE_LABELS = frozenset(label for label, p in POLARITY.items() if p <= -0.3)
MIXED_LABELS = frozenset(set(EMOTIONS) - POSITIVE_LABELS - NEGATIVE_LABELS - {"neutral"})

_INTENSIFIERS = frozenset(
    {"very", "so", "really", "extremely", "totally", "absolutely", "insanely", "super",
     "incredibly", "completely", "huge", "such", "much"}
)

#: Intercepts and slopes of the linear scorer. Chosen so that (a) plain text
#: lands on neutral above the 0.35 abstention line, and (b) two cue hits plus a
#: strong polarity push the matching label above ~0.85. Not fitted; documented
#: as such in docs/DECISIONS.md.
POS_BASE, POLARITY_SLOPE, CUE_SLOPE = -1.25, 2.70, 1.90
NEG_BASE = POS_BASE
MIXED_BASE, MIXED_CUE_SLOPE, MIXED_AROUSAL_SLOPE = -1.30, 1.70, 0.35
NEUTRAL_BASE, NEUTRAL_POLARITY, NEUTRAL_CUE = 0.95, 2.30, 1.10
CUE_MASS_CAP = 1.5
TOTAL_CUE_CAP = 2.0
EXPLAIN_TOP_K = 8


@dataclass(frozen=True)
class LexiconResult:
    probs: tuple[float, ...]
    valence: float
    arousal: float
    top_label: str
    top_prob: float
    explanation: tuple[tuple[str, float], ...]

    def as_map(self) -> dict[str, float]:
        return dict(zip(EMOTIONS, self.probs, strict=True))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _tokens(text: str) -> list[str]:
    return [match.group(0) for match in TOKEN_RE.finditer(text)]


def _mini_polarity(tokens: Sequence[str]) -> float:
    """Negation-aware mean valence in [-1, 1]. Only used without vaderSentiment."""
    scores: list[float] = []
    for index, token in enumerate(tokens):
        valence = _BUNDLED_VALENCE.get(token.lower())
        if valence is None:
            continue
        window = [t.lower() for t in tokens[max(0, index - 3) : index]]
        negated = any(word in _NEGATORS or word.endswith("n't") for word in window)
        scores.append((-valence * 0.74 if negated else valence) / 4.0)
    if not scores:
        return 0.0
    return _clamp(sum(scores) / max(1.0, math.sqrt(len(scores))), -1.0, 1.0)


class _Scorer:
    """Thin wrapper so the VADER / bundled choice happens exactly once."""

    def __init__(self) -> None:
        self._vader = SentimentIntensityAnalyzer() if SentimentIntensityAnalyzer else None
        self.lexicon: Mapping[str, float] = (
            self._vader.lexicon if self._vader is not None else _BUNDLED_VALENCE
        )

    def compound(self, text: str, tokens: Sequence[str]) -> float:
        if self._vader is not None:
            return float(self._vader.polarity_scores(text)["compound"])
        return _mini_polarity(tokens)


_scorer: _Scorer | None = None


def get_scorer() -> _Scorer:
    global _scorer
    if _scorer is None:
        _scorer = _Scorer()
    return _scorer


def _cue_masses(lowered: Sequence[str]) -> dict[str, float]:
    present = set(lowered)
    return {
        label: min(CUE_MASS_CAP, sum(w for token, w in index.items() if token in present))
        for label, index in CUE_INDEX.items()
    }


def score_text(text: str, explain: bool = True) -> LexiconResult:
    """Score ``text`` onto the 28 labels plus valence/arousal."""
    tokens = _tokens(text)
    lowered = [token.lower() for token in tokens]
    scorer = get_scorer()
    compound = _clamp(scorer.compound(text, tokens), -1.0, 1.0)
    masses = _cue_masses(lowered)

    emotion_mass = min(
        TOTAL_CUE_CAP, sum(mass for label, mass in masses.items() if label != "neutral")
    )

    probs: list[float] = []
    for label in EMOTIONS:
        mass = masses[label]
        if label == "neutral":
            logit = (
                NEUTRAL_BASE - NEUTRAL_POLARITY * abs(compound) - NEUTRAL_CUE * emotion_mass
            )
        elif label in POSITIVE_LABELS:
            logit = POS_BASE + POLARITY_SLOPE * compound + CUE_SLOPE * mass
        elif label in NEGATIVE_LABELS:
            logit = NEG_BASE - POLARITY_SLOPE * compound + CUE_SLOPE * mass
        else:
            logit = MIXED_BASE + MIXED_AROUSAL_SLOPE * abs(compound) + MIXED_CUE_SLOPE * mass
        probs.append(_sigmoid(logit))

    total = sum(probs)
    mean_polarity = (
        sum(p * POLARITY[label] for label, p in zip(EMOTIONS, probs, strict=True))
        / total
        if total
        else 0.0
    )
    valence = _clamp(0.65 * compound + 0.35 * mean_polarity, -1.0, 1.0)

    letters = sum(len(token) for token in tokens)
    caps = sum(1 for token in tokens for char in token if char.isupper())
    caps_ratio = caps / letters if letters else 0.0
    excl = min(text.count("!"), 3) / 3.0
    intensifiers = min(sum(1 for token in lowered if token in _INTENSIFIERS), 3) / 3.0
    arousal = _clamp(
        0.12
        + 0.42 * abs(compound)
        + 0.18 * excl
        + 0.22 * min(caps_ratio * 2.0, 1.0)
        + 0.06 * intensifiers
        + 0.20 * (emotion_mass / TOTAL_CUE_CAP),
        0.0,
        1.0,
    )

    best_index = max(range(NUM_LABELS), key=lambda i: (probs[i], -i))
    explanation = (
        _explain(tokens, lowered, EMOTIONS[best_index], scorer) if explain else ()
    )

    return LexiconResult(
        probs=tuple(probs),
        valence=round(valence, 3),
        arousal=round(arousal, 3),
        top_label=EMOTIONS[best_index],
        top_prob=probs[best_index],
        explanation=explanation,
    )


def _explain(
    tokens: Sequence[str],
    lowered: Sequence[str],
    top_label: str,
    scorer: _Scorer,
) -> tuple[tuple[str, float], ...]:
    """Token attribution for the top label, normalised to sum(|w|) == 1.

    This is not integrated gradients, and it does not pretend to be: it is the
    exact decomposition of what the lexicon scorer did. For the transformer path
    the same payload is filled by ``ml/explainer.py``.
    """
    if top_label == "neutral":
        return ()  # "neutral" is the absence of a signal; naming tokens would be a fiction

    cue_index = CUE_INDEX.get(top_label, {})
    sign = 1.0 if POLARITY[top_label] >= 0 else -1.0

    raw: list[tuple[int, str, float]] = []
    for position, (surface, token) in enumerate(zip(tokens, lowered, strict=True)):
        # Cue hits always push their own label up, so they are + by definition.
        weight = cue_index.get(token, 0.0)
        token_valence = scorer.lexicon.get(token)
        if token_valence is not None:
            weight += sign * 0.35 * (token_valence / 4.0)
        if abs(weight) > 1e-6:
            raw.append((position, surface, weight))

    if not raw:
        return ()

    strongest = sorted(raw, key=lambda item: -abs(item[2]))[:EXPLAIN_TOP_K]
    strongest.sort(key=lambda item: item[0])
    norm = sum(abs(item[2]) for item in strongest)
    return tuple((surface, round(weight / norm, 3)) for _, surface, weight in strongest)


def describe() -> dict[str, object]:
    """Diagnostics for /health: which lexicon is live and how big it is."""
    return {
        "scorer": "lexicon-fallback",
        "lexicon_source": LEXICON_SOURCE,
        "labels": NUM_LABELS,
        "cue_terms": sum(len(index) for index in CUE_INDEX.values()),
        "explain_top_k": EXPLAIN_TOP_K,
    }
