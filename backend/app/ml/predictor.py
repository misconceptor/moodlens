"""Predictor selection: the ONNX transformer if it exists, the lexicon if not.

Everything above this module (API, store, UI) talks to the ``Predictor``
protocol and never imports onnxruntime or vaderSentiment. That is what makes
"the demo never dies on a missing file" (spec 3.5) a property of the code rather
than a promise.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..config import Settings
from ..mapping.labels import EMOTIONS, NUM_LABELS
from . import lexicon_fallback

logger = logging.getLogger(__name__)

MAX_TOKENS = 128


@dataclass(frozen=True)
class RawPrediction:
    """Model output before mapping: no face, no emoji, no verdict."""

    probs: tuple[float, ...]
    valence: float
    arousal: float
    explanation: tuple[tuple[str, float], ...]
    degraded: bool
    model_version: str

    @property
    def top_label(self) -> str:
        return EMOTIONS[max(range(NUM_LABELS), key=lambda i: (self.probs[i], -i))]

    @property
    def top_prob(self) -> float:
        return max(self.probs)


class Predictor(Protocol):
    degraded: bool
    model_version: str

    def predict(self, text: str, explain: bool = True) -> RawPrediction: ...

    def info(self) -> dict[str, object]: ...


class LexiconPredictor:
    """B1 wrapped in the predictor protocol. Always available, always degraded."""

    degraded = True

    def __init__(self, model_version: str) -> None:
        self.model_version = model_version

    def predict(self, text: str, explain: bool = True) -> RawPrediction:
        result = lexicon_fallback.score_text(text, explain=explain)
        return RawPrediction(
            probs=result.probs,
            valence=result.valence,
            arousal=result.arousal,
            explanation=result.explanation,
            degraded=True,
            model_version=self.model_version,
        )

    def info(self) -> dict[str, object]:
        return {
            "kind": "lexicon",
            **lexicon_fallback.describe(),
            "model_version": self.model_version,
        }


class OnnxPredictor:
    """int8 transformer from ``training/artifacts``.

    Two artifacts are optional and degrade independently of the model itself:
    ``thresholds.json`` (per-label decision thresholds) and
    ``calibration.json`` (temperature). Missing thresholds fall back to 0.5 and a
    missing temperature to 1.0 — both are reported by ``/model-info`` so a
    calibrated claim is never made without the calibration file.
    """

    degraded = False

    def __init__(
        self,
        session,
        tokenizer,
        thresholds: dict[str, float],
        temperature: float,
        model_version: str,
        device: str,
        precision: str = "unknown",
        isotonic: dict[str, tuple[list[float], list[float]]] | None = None,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._thresholds = thresholds
        self._temperature = temperature
        self.model_version = model_version
        self._device = device
        self._precision = precision
        self._isotonic = isotonic
        self._input_names = [item.name for item in session.get_inputs()]

    def _calibrate(self, logits):
        """Isotonic curves when present, else a single temperature.

        ``logits`` is a 1-D array of 28 raw logits; numpy is imported here rather than at
        module scope because the lexicon fallback must run on an install without it.

        The two corrections are **alternatives, not stages**: the isotonic curves are
        fitted on raw probabilities, so applying temperature first would feed them
        different inputs than they were fitted on (measured: that composition doubled the
        gibberish confidence and moved the abstention rate from 6.5% to 3.7%).
        """
        import numpy as np

        probabilities = 1.0 / (1.0 + np.exp(-logits))
        if not self._isotonic:
            return 1.0 / (1.0 + np.exp(-logits / self._temperature))

        for position, label in enumerate(EMOTIONS):
            curve = self._isotonic.get(label)
            if not curve:
                continue
            xs, ys = curve
            probabilities[position] = np.interp(
                probabilities[position], np.asarray(xs), np.asarray(ys)
            )
        # Isotonic curves can output exactly 0 or 1 (they are fitted on step functions),
        # and "certain" breaks anything downstream that takes a log — entropy-based checks,
        # log loss, the emoji score display. No calibrated probability is ever absolute.
        return np.clip(probabilities, 0.001, 0.999)

    @classmethod
    def try_create(cls, settings: Settings) -> tuple[OnnxPredictor | None, str]:
        """Return ``(predictor, reason)``; the reason explains any refusal."""
        if not settings.onnx_model_path.exists():
            return None, "artifacts-missing"
        try:
            import numpy as np  # noqa: F401
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the image
            return None, f"runtime-missing:{exc.name}"

        try:  # pragma: no cover - requires the real artifact
            session = ort.InferenceSession(
                str(settings.onnx_model_path), providers=["CPUExecutionProvider"]
            )
            tokenizer = AutoTokenizer.from_pretrained(str(settings.artifacts_dir))
            thresholds = _load_thresholds(settings.thresholds_path)
            temperature = _load_temperature(settings.calibration_path)
            card = _load_card(settings)
            model_version = _load_model_version(settings) or settings.model_version
            precision = str(card.get("shipped_precision", "unknown"))
            isotonic = _load_isotonic(settings)
        except Exception as exc:  # pragma: no cover - corrupt artifact
            logger.warning("ONNX artifacts unusable, falling back to lexicon: %s", exc)
            return None, f"load-failed:{type(exc).__name__}"

        return (
            cls(
                session=session,
                tokenizer=tokenizer,
                thresholds=thresholds,
                temperature=temperature,
                model_version=model_version,
                device="cpu",
                precision=precision,
                isotonic=isotonic,
            ),
            "ok",
        )

    def predict(self, text: str, explain: bool = True) -> RawPrediction:  # pragma: no cover
        import numpy as np

        encoded = self._tokenizer(
            text,
            return_tensors="np",
            truncation=True,
            max_length=MAX_TOKENS,
            padding=True,
        )
        inputs = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in self._input_names and "token_type_ids" in encoded:
            inputs["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)

        outputs = self._session.run(None, inputs)
        logits = np.asarray(outputs[0])[0]
        if logits.shape[-1] != NUM_LABELS:
            raise ValueError(
                f"model returned {logits.shape[-1]} logits, expected {NUM_LABELS}"
            )

        probs = self._calibrate(logits).tolist()
        valence, arousal = self._read_vad(outputs)

        explanation: tuple[tuple[str, float], ...] = ()
        if explain:
            explanation = self._explain(text)

        return RawPrediction(
            probs=tuple(float(p) for p in probs),
            valence=valence,
            arousal=arousal,
            explanation=explanation,
            degraded=False,
            model_version=self.model_version,
        )

    def _read_vad(self, outputs: Sequence[object]) -> tuple[float, float]:  # pragma: no cover
        import numpy as np

        if len(outputs) < 2:
            return 0.0, 0.5
        head_b = np.asarray(outputs[1])[0]
        if head_b.size < 2:
            return 0.0, 0.5
        valence = float(max(-1.0, min(1.0, head_b[0])))
        arousal = float(max(0.0, min(1.0, head_b[1])))
        return round(valence, 3), round(arousal, 3)

    def _explain(self, text: str) -> tuple[tuple[str, float], ...]:  # pragma: no cover
        """Integrated gradients, when a float checkpoint is available.

        int8 ONNX graphs expose no usable gradients, so shipping only the
        quantized model means shipping without attributions. That is a
        deliberate, documented trade-off (docs/DECISIONS.md), not a silent [].
        """
        from .explainer import attribute

        return attribute(text, self.model_version)

    def info(self) -> dict[str, object]:
        return {
            "kind": "onnx",
            "precision": self._precision,
            "calibration": "isotonic" if self._isotonic else "temperature",
            "model_version": self.model_version,
            "max_tokens": MAX_TOKENS,
            "temperature": self._temperature,
            "device": self._device,
            "labels": NUM_LABELS,
            "thresholds": dict(self._thresholds),
        }


def _load_thresholds(path: Path) -> dict[str, float]:
    thresholds = {label: 0.5 for label in EMOTIONS}
    if not path.exists():
        return thresholds
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, dict):
        for label, value in raw.items():
            if label in thresholds and isinstance(value, (int, float)):
                thresholds[label] = float(value)
    return thresholds


def _load_card(settings: Settings) -> dict:
    """Parse ``artifacts/card.json`` (written by the exporter), or an empty dict."""
    card = settings.artifacts_dir / "card.json"
    if not card.exists():
        return {}
    try:
        payload = json.loads(card.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _load_isotonic(settings: Settings) -> dict[str, tuple[list[float], list[float]]] | None:
    """Per-label isotonic curves, if the artifact ships them.

    Shape: ``{"curves": {label: {"x": [...], "y": [...]}}}``. Absent means temperature
    is the only correction, which is honestly reported as such.
    """
    path = settings.artifacts_dir / "isotonic.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    curves = payload.get("curves") if isinstance(payload, dict) else None
    if not isinstance(curves, dict) or not curves:
        return None

    parsed: dict[str, tuple[list[float], list[float]]] = {}
    for label, points in curves.items():
        if not isinstance(points, dict):
            continue
        xs, ys = points.get("x"), points.get("y")
        if isinstance(xs, list) and isinstance(ys, list) and len(xs) == len(ys) > 1:
            parsed[str(label)] = ([float(value) for value in xs], [float(value) for value in ys])
    return parsed or None


def _load_model_version(settings: Settings) -> str | None:
    """Read the version the artifact itself reports.

    The card is written by the exporter and names the backbone that was actually
    trained. Trusting ``settings.model_version`` instead would let a bert-tiny
    artifact serve under a "distilroberta" label — a quiet lie of exactly the kind
    the degradation flags exist to prevent.
    """
    version = _load_card(settings).get("model_version")
    return str(version) if isinstance(version, str) and version else None


def _load_temperature(path: Path) -> float:
    if not path.exists():
        return 1.0
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    temperature = raw.get("temperature") if isinstance(raw, dict) else None
    if isinstance(temperature, (int, float)) and temperature > 0:
        return float(temperature)
    return 1.0


class PredictorRegistry:
    """Process-wide predictor plus the reason it is what it is."""

    def __init__(self, predictor: Predictor, reason: str) -> None:
        self.predictor = predictor
        self.reason = reason

    @property
    def degraded(self) -> bool:
        return bool(self.predictor.degraded)

    @classmethod
    def build(cls, settings: Settings) -> PredictorRegistry:
        onnx_predictor, reason = OnnxPredictor.try_create(settings)
        if onnx_predictor is not None:
            logger.info("predictor: ONNX transformer (%s)", settings.model_version)
            return cls(onnx_predictor, reason)

        logger.warning("predictor: B1 lexicon fallback, degraded=true (reason: %s)", reason)
        return cls(LexiconPredictor(settings.fallback_model_version), reason)
