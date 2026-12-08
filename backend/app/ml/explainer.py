"""Integrated gradients over input embeddings (spec 3.7).

Only usable when a *float* PyTorch checkpoint is shipped alongside the int8 ONNX
model: a quantized graph has no gradients, so ``available()`` is part of the
contract and the predictor honestly returns no attribution when it is False.

The checkpoint is the one written by ``training/train.py`` (two heads over
mean-pooled states), loaded through ``app.ml.torch_model.load_checkpoint`` rather
than a stock ``AutoModelForSequenceClassification`` — the attribution has to run
on exactly the module tree that produced the weights.

32 steps, zero embedding baseline, attributions summed to the token level.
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

#: Written by training/train.py; the ONNX model sits next to it.
_CHECKPOINT_DIR = REPO_ROOT / "training" / "artifacts" / "torch"
CHECKPOINT_FILE = "two_head.pt"


def available(checkpoint_dir: Path | None = None) -> bool:
    """True only when both a torch checkpoint and the torch runtime are present."""
    directory = checkpoint_dir or _CHECKPOINT_DIR
    if not (directory / CHECKPOINT_FILE).exists():
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _load():  # pragma: no cover - requires the float checkpoint
    from .torch_model import load_checkpoint

    return load_checkpoint(_CHECKPOINT_DIR)


def attribute(
    text: str, model_version: str, label: str | None = None
) -> tuple[tuple[str, float], ...]:  # pragma: no cover - requires torch
    """Signed, L1-normalised attributions for the top label's token embeddings."""
    if not available():
        return ()
    try:
        import torch

        model, tokenizer, meta = _load()
    except Exception as exc:
        logger.warning("explainer unavailable (%s): %s", model_version, exc)
        return ()

    try:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=int(meta.get("max_len", 128)),
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        embeddings = model.backbone.get_input_embeddings()(input_ids)

        with torch.no_grad():
            emotion_logits, _ = model(input_ids, attention_mask)
        target = LABEL_INDEX[label] if label else int(torch.argmax(emotion_logits[0]))

        gradients = torch.zeros_like(embeddings)
        for step in range(1, IG_STEPS + 1):
            alpha = step / IG_STEPS
            scaled = (alpha * embeddings).detach().requires_grad_(True)
            emotion, _ = model.forward_from_embeddings(scaled, attention_mask)
            emotion[0, target].backward()
            gradients += scaled.grad

        token_attr = ((gradients / IG_STEPS) * embeddings).sum(dim=-1)[0]

        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        specials = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}
        weights: list[tuple[int, str, float]] = []
        for position, (token, value) in enumerate(
            zip(tokens, token_attr.tolist(), strict=True)
        ):
            if token in specials:
                continue
            clean = token.replace("Ġ", "").replace("▁", "").strip()
            if clean:
                weights.append((position, clean, float(value)))

        norm = sum(abs(weight) for _, _, weight in weights)
        if norm <= 0:
            return ()
        normalised = [(pos, token, weight / norm) for pos, token, weight in weights]
        strongest = sorted(normalised, key=lambda item: -abs(item[2]))[:TOP_K]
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
