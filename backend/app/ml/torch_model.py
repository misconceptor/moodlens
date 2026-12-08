"""The served model definition — shared by training and the explainer.

This lives in ``backend/app/ml`` rather than ``training/`` on purpose: the
integrated-gradients explainer has to rebuild the *exact* module tree that
produced the weights, and the backend must never import from ``training/``.

Loading is lazy (``torch`` is only touched when a caller asks for a checkpoint),
so the API boots on an image without torch installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

CHECKPOINT_NAME = "two_head.pt"
META_NAME = "two_head.json"


class TwoHeadModel(nn.Module):
    """Backbone + 28 emotion logits + (valence, arousal) logits (spec §3.2).

    Mean pooling over non-pad tokens rather than the CLS vector: for sentence-level
    affect, averaging token states is both stronger and less sensitive to the
    backbone's pretraining objective.
    """

    def __init__(self, backbone: str, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_labels = num_labels
        self.backbone = AutoModel.from_pretrained(backbone)
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.emotion = nn.Linear(hidden, num_labels)
        self.vad = nn.Linear(hidden, 2)

    def pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        states = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return _mean_pool(states.last_hidden_state, attention_mask)

    def pooled_from_embeddings(
        self, embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Same pooling, but from input embeddings — what integrated gradients perturbs."""
        states = self.backbone(inputs_embeds=embeddings, attention_mask=attention_mask)
        return _mean_pool(states.last_hidden_state, attention_mask)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.dropout(self.pooled(input_ids, attention_mask))
        return self.emotion(pooled), self.vad(pooled)

    def forward_from_embeddings(
        self, embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.dropout(self.pooled_from_embeddings(embeddings, attention_mask))
        return self.emotion(pooled), self.vad(pooled)


def _mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


def save_checkpoint(
    model: TwoHeadModel, tokenizer, directory: Path, max_len: int
) -> Path:
    """Write weights + tokenizer + metadata so ``load_checkpoint`` is symmetric."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone": model.backbone_name,
            "num_labels": model.num_labels,
            "max_len": max_len,
        },
        directory / CHECKPOINT_NAME,
    )
    tokenizer.save_pretrained(str(directory))
    (directory / META_NAME).write_text(
        json.dumps(
            {
                "backbone": model.backbone_name,
                "num_labels": model.num_labels,
                "max_len": max_len,
                "pooling": "mean",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return directory / CHECKPOINT_NAME


def load_checkpoint(directory: Path) -> tuple[TwoHeadModel, object, dict]:
    """Rebuild the model and tokenizer from ``save_checkpoint`` output."""
    payload = torch.load(directory / CHECKPOINT_NAME, map_location="cpu", weights_only=False)
    model = TwoHeadModel(payload["backbone"], payload["num_labels"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(directory))
    meta = json.loads((directory / META_NAME).read_text(encoding="utf-8"))
    return model, tokenizer, meta
