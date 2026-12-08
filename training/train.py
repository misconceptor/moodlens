"""W3: two-head distilroberta fine-tune (spec §3.1–§3.3).

Head A — 28 sigmoid emotion logits, ``BCEWithLogitsLoss`` with inverse-frequency
``pos_weight`` from ``training/data/stats.json``. Multi-label on purpose: softmax
would force "bittersweet" to pick a side.

Head B — valence (``tanh``) and arousal (``sigmoid``), ``SmoothL1 * 0.3`` against
the weak VAD targets in the JSONL. This is the supervision that makes the face
move continuously instead of switching between seven poses.

The same command runs the local CPU smoke test and the full Colab run; nothing
about the script knows which one it is.

    python training/train.py --limit 2000 --epochs 1     # smoke, ~5 min on 16 CPU threads
    python training/train.py                             # full recipe from configs/train.yaml

Writes ``artifacts/torch/`` (best checkpoint + tokenizer) and
``artifacts/train_report.json`` — metrics, timings, library versions, device, git
SHA, config, checksums. The report is rewritten after **every** epoch so a
preempted free-GPU session still leaves an auditable trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402

from eval import metrics  # noqa: E402

try:  # pragma: no cover - the import failure path is the message, not logic
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "training/train.py needs the train extra:\n"
        "  pip install -e '.[train]'\n"
        f"missing module: {exc.name}"
    ) from exc

from app.ml.torch_model import TwoHeadModel, save_checkpoint  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_DIR = REPO_ROOT / "training" / "data"
ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"
TORCH_DIR = ARTIFACT_DIR / "torch"
REPORT_PATH = ARTIFACT_DIR / "train_report.json"
CONFIG_PATH = REPO_ROOT / "training" / "configs" / "train.yaml"

DEFAULTS: dict[str, object] = {
    "backbone": "distilroberta-base",
    "max_len": 128,
    "seed": 42,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "epochs": 3,
    "batch_size": 16,
    "warmup_ratio": 0.10,
    "head_b_weight": 0.3,
    "grad_clip": 1.0,
}


@dataclass(frozen=True)
class Example:
    text: str
    labels: tuple[str, ...]
    valence: float
    arousal: float


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Flat config assembled from the YAML's nested sections (CLI wins, in main)."""
    config = dict(DEFAULTS)
    if not path.exists():
        return config

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("backbone", "max_len", "seed"):
        if key in raw:
            config[key] = raw[key]

    optim = raw.get("optim") or {}
    for key in ("lr", "weight_decay", "epochs", "batch_size", "warmup_ratio"):
        if key in optim:
            config[key] = optim[key]

    loss = raw.get("loss") or {}
    if "head_b_weight" in loss:
        config["head_b_weight"] = loss["head_b_weight"]

    return config


def load_split(name: str, limit: int = 0) -> list[Example]:
    path = DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing — run training/prepare_data.py first")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                Example(
                    text=row["text"],
                    labels=tuple(row["labels"]),
                    valence=float(row.get("valence", 0.0)),
                    arousal=float(row.get("arousal", 0.5)),
                )
            )
            if limit and len(rows) >= limit:
                break
    return rows


def label_matrix(examples: list[Example]) -> np.ndarray:
    return metrics.to_matrix([{"labels": list(row.labels)} for row in examples], EMOTIONS)


def pos_weight_for(examples: list[Example]) -> torch.Tensor:
    """Inverse-frequency pos_weight, from stats.json when present."""
    stats_path = DATA_DIR / "stats.json"
    labels = list(EMOTIONS)
    if stats_path.exists():
        weights = json.loads(stats_path.read_text(encoding="utf-8")).get("pos_weight", {})
        values = [float(weights.get(label, 1.0)) for label in labels]
    else:
        counts = label_matrix(examples).sum(axis=0)
        total = len(examples)
        values = [
            float(min((total - count) / count, 50.0)) if count else 1.0 for count in counts
        ]
    return torch.tensor(values, dtype=torch.float32)


class EmotionDataset(Dataset):
    """Pre-tokenised split.

    ``pad_to_max=True`` pads every example to ``max_len`` (what the first Colab run
    used). ``pad_to_max=False`` keeps sequences at their natural length and lets the
    collate function pad per batch — GoEmotions comments are short, so static padding
    wastes roughly half the compute on padding tokens.
    """

    def __init__(
        self, examples: list[Example], tokenizer, max_len: int, pad_to_max: bool = True
    ) -> None:
        self.size = len(examples)
        self.labels = torch.tensor(label_matrix(examples), dtype=torch.float32)
        self.vad = torch.tensor(
            [[row.valence, row.arousal] for row in examples], dtype=torch.float32
        )
        encoded = tokenizer(
            [row.text for row in examples],
            truncation=True,
            max_length=max_len,
            padding="max_length" if pad_to_max else False,
            return_tensors="pt" if pad_to_max else None,
        )
        if pad_to_max:
            self.input_ids = encoded["input_ids"]
            self.attention_mask = encoded["attention_mask"]
        else:
            # Ragged by construction; the collate function pads per batch.
            self.input_ids = [torch.tensor(ids, dtype=torch.long) for ids in encoded["input_ids"]]
            self.attention_mask = [
                torch.tensor(mask, dtype=torch.long) for mask in encoded["attention_mask"]
            ]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
            "vad": self.vad[index],
        }


def make_collate(pad_token_id: int):
    """Pad a batch to its own longest sequence (dynamic padding)."""

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        width = max(item["input_ids"].shape[-1] for item in batch)
        input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for row, item in enumerate(batch):
            length = item["input_ids"].shape[-1]
            input_ids[row, :length] = item["input_ids"]
            attention[row, :length] = item["attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": torch.stack([item["labels"] for item in batch]),
            "vad": torch.stack([item["vad"] for item in batch]),
        }

    return collate


def head_losses(
    emotion_logits: torch.Tensor,
    vad_logits: torch.Tensor,
    labels: torch.Tensor,
    vad_targets: torch.Tensor,
    pos_weight: torch.Tensor,
    head_b_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BCE on Head A + weighted SmoothL1 on Head B (spec §3.3)."""
    bce = nn.functional.binary_cross_entropy_with_logits(
        emotion_logits, labels, pos_weight=pos_weight
    )
    prediction = torch.stack(
        [torch.tanh(vad_logits[:, 0]), torch.sigmoid(vad_logits[:, 1])], dim=1
    )
    smooth = nn.functional.smooth_l1_loss(prediction, vad_targets)
    return bce + head_b_weight * smooth, bce, smooth


def evaluate(
    model: TwoHeadModel,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
    head_b_weight: float,
    use_amp: bool = False,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    probabilities: list[np.ndarray] = []
    vad_outputs: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            vad_targets = batch["vad"].to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                emotion_logits, vad_logits = model(input_ids, attention_mask)
                loss, _, _ = head_losses(
                    emotion_logits, vad_logits, labels, vad_targets, pos_weight, head_b_weight
                )
            total_loss += float(loss.item()) * len(input_ids)
            probabilities.append(torch.sigmoid(emotion_logits.float()).cpu().numpy())
            vad_outputs.append(
                torch.stack(
                    [torch.tanh(vad_logits[:, 0]), torch.sigmoid(vad_logits[:, 1])], dim=1
                )
                .float()
                .cpu()
                .numpy()
            )

    return {
        "loss": total_loss / max(len(loader.dataset), 1),
        "probs": np.vstack(probabilities) if probabilities else np.zeros((0, len(EMOTIONS))),
        "vad": np.vstack(vad_outputs) if vad_outputs else np.zeros((0, 2)),
    }


def dev_summary(
    probs: np.ndarray, vad: np.ndarray, examples: list[Example]
) -> dict[str, object]:
    """Selection metrics: macro-F1 at 0.5, plus Head B's Pearson r and MAE."""
    y_true = label_matrix(examples)
    predicted = (probs >= 0.5).astype(np.int8)
    summary = metrics.summarise(y_true, predicted, list(EMOTIONS))

    target_valence = np.array([row.valence for row in examples], dtype=float)
    target_arousal = np.array([row.arousal for row in examples], dtype=float)
    produced_valence = vad[:, 0] if len(vad) else np.zeros_like(target_valence)
    produced_arousal = vad[:, 1] if len(vad) else np.zeros_like(target_arousal)

    def pearson(left: np.ndarray, right: np.ndarray) -> float:
        if left.std() < 1e-8 or right.std() < 1e-8:
            return 0.0
        return float(np.corrcoef(left, right)[0, 1])

    return {
        "macro_f1_at_0.5": summary["macro_f1"],
        "micro_f1_at_0.5": summary["micro_f1"],
        "valence_pearson": round(pearson(produced_valence, target_valence), 4),
        "valence_mae": round(float(np.abs(produced_valence - target_valence).mean()), 4),
        "arousal_mae": round(float(np.abs(produced_arousal - target_arousal).mean()), 4),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # pragma: no cover - not a git checkout
        return "unknown"


def environment(device: torch.device) -> dict[str, object]:
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
    }


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(payload: dict[str, object]) -> None:
    """Atomic write: a preempted session must never leave a truncated report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT_PATH)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=0, help="rows per split (smoke test)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="override the output directory (smoke runs must not touch shipping artifacts)",
    )
    parser.add_argument(
        "--amp", action="store_true", help="fp16 autocast + grad scaling (CUDA only)"
    )
    parser.add_argument(
        "--dynamic-padding",
        action="store_true",
        help="pad per batch instead of to max_len (faster; does not change the maths)",
    )
    args = parser.parse_args()

    if args.artifacts_dir:
        global TORCH_DIR, REPORT_PATH
        TORCH_DIR = args.artifacts_dir / "torch"
        REPORT_PATH = args.artifacts_dir / "train_report.json"

    config = load_config(args.config)
    for key, value in (
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("lr", args.lr),
        ("backbone", args.backbone),
    ):
        if value is not None:
            config[key] = value

    seed_everything(int(config["seed"]))
    device = resolve_device(args.device)

    train_examples = load_split("train", args.limit)
    dev_examples = load_split("dev", args.limit)
    if not train_examples or not dev_examples:
        raise SystemExit("empty split — check --limit")

    print(
        f"device={device} backbone={config['backbone']} train={len(train_examples)} "
        f"dev={len(dev_examples)} epochs={config['epochs']} "
        f"batch={config['batch_size']} lr={config['lr']}"
    )

    tokenizer = AutoTokenizer.from_pretrained(str(config["backbone"]))
    max_len = int(config["max_len"])
    collate = None
    if args.dynamic_padding:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        collate = make_collate(int(pad_id))
    train_loader = DataLoader(
        EmotionDataset(train_examples, tokenizer, max_len, pad_to_max=not args.dynamic_padding),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )
    dev_loader = DataLoader(
        EmotionDataset(dev_examples, tokenizer, max_len, pad_to_max=not args.dynamic_padding),
        batch_size=int(config["batch_size"]) * 2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    if args.amp and not use_amp:
        print("note: --amp ignored on CPU")

    model = TwoHeadModel(str(config["backbone"]), len(EMOTIONS)).to(device)
    pos_weight = pos_weight_for(train_examples).to(device)
    head_b_weight = float(config["head_b_weight"])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )
    total_steps = max(len(train_loader) * int(config["epochs"]), 1)
    warmup_steps = int(total_steps * float(config["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    report: dict[str, object] = {
        "model_version": f"{str(config['backbone']).replace('/', '-')}-goemotions-v1",
        "git_sha": git_sha(),
        "environment": environment(device),
        "config": {**dict(config), "amp": use_amp, "dynamic_padding": args.dynamic_padding},
        "splits": {"train": len(train_examples), "dev": len(dev_examples)},
        "epochs": [],
        "best": None,
    }
    write_report(report)

    best_macro = -1.0
    started_training = time.perf_counter()

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        epoch_started = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            vad_targets = batch["vad"].to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                emotion_logits, vad_logits = model(input_ids, attention_mask)
                loss, _, _ = head_losses(
                    emotion_logits, vad_logits, labels, vad_targets, pos_weight, head_b_weight
                )

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
                optimizer.step()
            scheduler.step()

            running_loss += float(loss.item()) * len(input_ids)
            seen += len(input_ids)

            if step % args.log_every == 0 or step == len(train_loader):
                elapsed = time.perf_counter() - epoch_started
                steps_per_second = step / max(elapsed, 1e-9)
                remaining_min = (len(train_loader) - step) / max(steps_per_second, 1e-9) / 60
                print(
                    f"  epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {running_loss / seen:.4f} {seen / max(elapsed, 1e-9):.1f} ex/s "
                    f"eta {remaining_min:.1f} min",
                    flush=True,
                )

        dev = evaluate(
            model, dev_loader, device, pos_weight, head_b_weight, use_amp=use_amp
        )
        summary = dev_summary(dev["probs"], dev["vad"], dev_examples)
        record = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 4),
            "dev_loss": round(float(dev["loss"]), 4),
            "seconds": round(time.perf_counter() - epoch_started, 1),
            **summary,
        }
        epochs_log = report["epochs"]
        assert isinstance(epochs_log, list)
        epochs_log.append(record)
        print(
            f"epoch {epoch}: dev macro-F1 {summary['macro_f1_at_0.5']:.4f} "
            f"micro-F1 {summary['micro_f1_at_0.5']:.4f} "
            f"valence r {summary['valence_pearson']:+.3f} ({record['seconds']}s)",
            flush=True,
        )

        if float(summary["macro_f1_at_0.5"]) > best_macro:
            best_macro = float(summary["macro_f1_at_0.5"])
            checkpoint = save_checkpoint(model, tokenizer, TORCH_DIR, max_len)
            report["best"] = {"epoch": epoch, **summary}
            report["artifacts"] = {
                "torch/two_head.pt": digest(checkpoint),
                "torch/two_head.json": digest(TORCH_DIR / "two_head.json"),
            }
            print(f"  saved checkpoint (best macro-F1 {best_macro:.4f})", flush=True)

        report["elapsed_s"] = round(time.perf_counter() - started_training, 1)
        write_report(report)

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_report(report)
    print(f"\nreport: {REPORT_PATH}")
    print(f"checkpoint: {TORCH_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

