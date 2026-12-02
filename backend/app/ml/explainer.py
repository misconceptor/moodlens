"""Integrated gradients over input embeddings (spec 3.7).

Only usable when a *float* PyTorch checkpoint is shipped alongside the int8
ONNX model: a quantized graph has no gradients, so ``available()`` is part of the
contract and the predictor honestly returns no attribution when it is False.

The algorithm is integrated gradients with a zero embedding baseline and 32
steps, implemented directly on top of autograd (the same computation
``captum.attr.IntegratedGradients`` performs) so that torch is the only extra
dependency on this path.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from ..config import REPO_ROOT
from ..mapping.labels import EMOTIONS, LABEL_INDEX

logger = logging.getLogger(__name__)

IG_STEPS = 32
TOP_K = 8

#: Captum-compatible default; changing it changes the reported attributions.
_CHECKPOINT_DIR = REPO_ROOT / "training" / "artifacts" / "torch"


def available(checkpoint_dir: Path | None = None) -> bool:
    """True only when both a torch checkpoint and the torch runtime are present."""
    directory = checkpoint_dir or _CHECKPOINT_DIR
    if not (directory / "config.json").exists():
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _load():  # pragma: no cover - requires the float checkpoint
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(_CHECKPOINT_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(_CHECKPOINT_DIR))
    model.eval()
    return tokenizer, model


def attribute(
    text: str, model_version: str, label: str | None = None
) -> tuple[tuple[str, float], ...]:  # pragma: no cover - requires torch
    """Signed, L1-normalised attributions for the top label's token embeddings."""
    if not available():
        return ()
    try:
        import torch

        tokenizer, model = _load()
    except Exception as exc:
        logger.warning("explainer unavailable (%s): %s", model_version, exc)
        return ()

    try:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")

        embeddings = model.get_input_embeddings()(input_ids)
        baseline = torch.zeros_like(embeddings)

        with torch.no_grad():
            logits = model(inputs_embeds=embeddings, attention_mask=attention_mask).logits[0]
        target_index = LABEL_INDEX[label] if label else int(torch.argmax(logits))

        total_grad = torch.zeros_like(embeddings)
        for step in range(1, IG_STEPS + 1):
            alpha = step / IG_STEPS
            scaled = (baseline + alpha * (embeddings - baseline)).detach().requires_grad_(True)
            out = model(inputs_embeds=scaled, attention_mask=attention_mask).logits[0, target_index]
            out.backward()
            total_grad += scaled.grad

        average_grad = total_grad / IG_STEPS
        token_attr = (average_grad * (embeddings - baseline)).sum(dim=-1)[0]

        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        weights: list[tuple[int, str, float]] = []
        for position, (token, value) in enumerate(
            zip(tokens, token_attr.tolist(), strict=True)
        ):
            if token in {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}:
                continue
            clean = token.replace("Ġ", "").replace("▁", "").strip()
            if clean:
                weights.append((position, clean, float(value)))

        norm = sum(abs(weight) for _, _, weight in weights)
        if norm <= 0:
            return ()
        weights = [(position, token, weight / norm) for position, token, weight in weights]
        strongest = sorted(weights, key=lambda item: -abs(item[2]))[:TOP_K]
        strongest.sort(key=lambda item: item[0])
        return tuple((token, round(weight, 3)) for _, token, weight in strongest)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("explainer failed, returning no attributions: %s", exc)
        return ()


def describe() -> dict[str, object]:
    return {
        "explanation_available": available(),
        "method": "integrated-gradients",
        "steps": IG_STEPS,
        "top_k": TOP_K,
        "labels": len(EMOTIONS),
    }
