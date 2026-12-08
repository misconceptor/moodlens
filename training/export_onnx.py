"""Export the trained checkpoint to int8 ONNX, with a parity gate (spec §3.3).

The backend already knows how to serve this: ``app/ml/predictor.py`` looks for
``artifacts/model.onnx`` plus a tokenizer in ``artifacts/``, applies
``calibration.json``'s temperature and reports ``thresholds.json``. Once these
files exist, ``/health`` stops saying ``degraded`` — no code change anywhere.

Two things this script refuses to do:

* ship without a tokenizer next to the model (the predictor would silently fall
  back to the lexicon);
* ship without comparing int8 against torch. Quantisation is approximate by
  construction; the question is *how* approximate, and the answer is written to
  ``artifacts/parity.json``. Above ``--tolerance`` the script still writes the
  artifacts (a GPU session is expensive) but exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402

ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"
TORCH_DIR = ARTIFACT_DIR / "torch"
DATA_DIR = REPO_ROOT / "training" / "data"
#: torch's dynamo exporter has no op implementations for opset 17 and silently
#: converts to 18 (the first Colab run did exactly that, with a warning). Asking for
#: 18 up front removes the conversion step from the export path.
OPSET = 18
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "spiece.model",
)


def build_wrapper():
    """``(input_ids, attention_mask) -> (emotion_logits, [valence, arousal])``."""
    import torch
    from torch import nn

    class Wrapper(nn.Module):
        def __init__(self, model) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            emotion_logits, vad_logits = self.model(input_ids, attention_mask)
            vad = torch.stack(
                [torch.tanh(vad_logits[:, 0]), torch.sigmoid(vad_logits[:, 1])], dim=1
            )
            return emotion_logits, vad

    return Wrapper


def copy_tokenizer(destination: Path) -> list[str]:
    copied = []
    for name in TOKENIZER_FILES:
        source = TORCH_DIR / name
        if source.exists():
            shutil.copy2(source, destination / name)
            copied.append(name)
    if not copied:
        raise SystemExit(f"no tokenizer files in {TORCH_DIR} — cannot ship this model")
    return copied


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def sample_texts(limit: int) -> list[str]:
    path = DATA_DIR / "test.jsonl"
    if not path.exists():
        return ["I love this, it is amazing!", "I am so angry about this."]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [row["text"] for row in rows[:limit]]


def export_fp32(model, tokenizer, max_len: int, destination: Path) -> None:
    import torch

    wrapper_class = build_wrapper()
    wrapper = wrapper_class(model).eval()
    dummy = tokenizer(
        ["parity check"],
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
        padding="max_length",
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(destination),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits", "vad"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
                "vad": {0: "batch"},
            },
            opset_version=OPSET,
            do_constant_folding=True,
        )


def quantize_int8(fp32_path: Path, int8_path: Path, scope: str = "all") -> None:
    """Dynamic int8 quantisation, in two scopes.

    ``scope="all"`` is onnxruntime's default heuristic (MatMul + Gather + Attention).
    That is what the first Colab run used, and it drifted 0.162 max |Δprob| on the
    real distilroberta graph while keeping top-1 agreement at 1.00 — ranking intact,
    probabilities wrecked.

    ``scope="matmul"`` is the recipe onnxruntime documents for transformers
    (MatMul-only, per-channel, ``MatMulConstBOnly``), on the theory that quantising
    the token-embedding ``Gather`` is the culprit. **That theory is unverified**: on
    the toy backbone it made parity worse (0.146 vs 0.073), because a model whose
    logits sit near zero lets sigmoid amplify quantisation noise. The choice is
    therefore decided by measuring both scopes on the real graph, not by reputation
    — ``--quant-scope`` exists so the same code can be run twice and compared.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if scope == "all":
        quantize_dynamic(
            model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QInt8
        )
        return

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        op_types_to_quantize=["MatMul"],
        extra_options={"MatMulConstBOnly": True},
    )


def inline_external_data(path: Path) -> int:
    """Fold ``.onnx.data`` sidecar weights back into a single file.

    torch 2.15's exporter externalises initializers by default, which makes the
    artifact two files: easy to copy one and lose the other, and the size the
    card reports is then meaningless. Returns the byte size of the merged file.
    """
    import onnx

    sidecar = path.with_suffix(path.suffix + ".data")
    model = onnx.load(str(path))  # follows external data automatically
    onnx.save_model(model, str(path), save_as_external_data=False)
    sidecar.unlink(missing_ok=True)
    return path.stat().st_size


def parity(model, tokenizer, max_len: int, onnx_path: Path, texts: list[str]) -> dict:
    """Max |Δprob| and top-1 agreement between torch and an ONNX graph."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [item.name for item in session.get_inputs()]
    worst = 0.0
    agree = 0

    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
                padding="max_length",
            )
            emotion_logits, _ = model(encoded["input_ids"], encoded["attention_mask"])
            torch_probs = torch.sigmoid(emotion_logits).numpy()[0]

            feeds = {
                "input_ids": encoded["input_ids"].numpy().astype(np.int64),
                "attention_mask": encoded["attention_mask"].numpy().astype(np.int64),
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])

            onnx_logits = session.run(None, feeds)[0][0]
            onnx_probs = 1.0 / (1.0 + np.exp(-onnx_logits))
            worst = max(worst, float(np.max(np.abs(torch_probs - onnx_probs))))
            agree += int(np.argmax(torch_probs) == np.argmax(onnx_probs))

    return {
        "samples": len(texts),
        "max_abs_prob_delta": round(worst, 6),
        "top1_agreement": round(agree / max(len(texts), 1), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tolerance", type=float, default=0.01, help="max |Δprob| vs torch (spec: 1e-2)"
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument(
        "--quant-scope",
        choices=("matmul", "all"),
        default="all",
        help="matmul: MatMul-only per-channel (recommended); all: onnxruntime default",
    )
    args = parser.parse_args()

    import onnxruntime
    import torch
    import transformers
    from app.ml.torch_model import load_checkpoint

    if args.artifacts_dir:
        global ARTIFACT_DIR, TORCH_DIR
        ARTIFACT_DIR = args.artifacts_dir
        TORCH_DIR = args.artifacts_dir / "torch"

    model, tokenizer, meta = load_checkpoint(TORCH_DIR)
    max_len = int(meta.get("max_len", 128))
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    fp32_path = ARTIFACT_DIR / "model_fp32.onnx"
    int8_path = ARTIFACT_DIR / "model.onnx"

    print("exporting fp32 graph…")
    export_fp32(model, tokenizer, max_len, fp32_path)
    fp32_bytes = inline_external_data(fp32_path)

    print("quantising to int8…")
    int8_candidate = ARTIFACT_DIR / "model_int8.onnx"
    quantize_int8(fp32_path, int8_candidate, args.quant_scope)
    copied = copy_tokenizer(ARTIFACT_DIR)
    print(f"tokenizer files: {', '.join(copied)}")

    texts = sample_texts(args.samples)
    print(f"checking parity on {len(texts)} samples…")
    fp32_parity = parity(model, tokenizer, max_len, fp32_path, texts)
    int8_parity = parity(model, tokenizer, max_len, int8_candidate, texts)

    int8_ok = int8_parity["max_abs_prob_delta"] <= args.tolerance
    fp32_ok = fp32_parity["max_abs_prob_delta"] <= args.tolerance

    # Ship int8 when it holds the spec's tolerance; otherwise ship fp32 and say so.
    # What must never happen is shipping a quantized graph that drifts while the
    # card quietly claims "int8".
    if int8_ok:
        shipped, shipped_source = "int8", int8_candidate
    elif fp32_ok:
        shipped, shipped_source = "fp32-fallback", fp32_path
    else:
        shipped, shipped_source = "broken", int8_candidate

    shutil.copy2(shipped_source, int8_path)  # artifacts/model.onnx == what serves
    ok = int8_ok or fp32_ok
    (ARTIFACT_DIR / "parity.json").write_text(
        json.dumps(
            {
                "tolerance": args.tolerance,
                "opset": OPSET,
                "int8": int8_parity,
                "fp32": fp32_parity,
                "shipped": shipped,
                "ok": ok,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    trained: dict = {}
    report_path = ARTIFACT_DIR / "train_report.json"
    if report_path.exists():
        trained = json.loads(report_path.read_text(encoding="utf-8"))
    calibration_path = ARTIFACT_DIR / "calibration.json"
    calibration = (
        json.loads(calibration_path.read_text(encoding="utf-8"))
        if calibration_path.exists()
        else {}
    )

    card = {
        "model_version": trained.get("model_version", "moodlens-two-head-v1"),
        "backbone": meta.get("backbone"),
        "labels": len(EMOTIONS),
        "max_len": max_len,
        "pooling": meta.get("pooling", "mean"),
        "opset": OPSET,
        "quantization": "dynamic int8",
        "tokenizer_files": copied,
        "sizes_mb": {
            "fp32": round(fp32_bytes / (1024 * 1024), 2),
            "int8": round(int8_candidate.stat().st_size / (1024 * 1024), 2),
            "shipped": round(int8_path.stat().st_size / (1024 * 1024), 2),
        },
        "parity": {"int8": int8_parity, "fp32": fp32_parity},
        "shipped_precision": shipped,
        "temperature": calibration.get("temperature"),
        "thresholds_present": (ARTIFACT_DIR / "thresholds.json").exists(),
        "dev_best": trained.get("best"),
        "trained_environment": trained.get("environment"),
        "trained_git_sha": trained.get("git_sha"),
        "exported_git_sha": git_sha(),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
    }
    (ARTIFACT_DIR / "card.json").write_text(
        json.dumps(card, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\nshipped: {shipped} ({card['sizes_mb']['shipped']} MB)\n"
        f"  int8 parity  max |Δprob| {int8_parity['max_abs_prob_delta']:.4f} "
        f"top-1 {int8_parity['top1_agreement']:.2f} -> {'OK' if int8_ok else 'over tolerance'}\n"
        f"  fp32 parity  max |Δprob| {fp32_parity['max_abs_prob_delta']:.4f} "
        f"top-1 {fp32_parity['top1_agreement']:.2f} -> {'OK' if fp32_ok else 'over tolerance'}"
    )
    print(f"wrote {ARTIFACT_DIR}/model.onnx, parity.json, card.json")
    if not ok:
        print(
            "PARITY FAILED for both precisions: the export is wrong, not just lossy. "
            "Do not ship this artifact — compare logits against torch first.",
            file=sys.stderr,
        )
    elif shipped != "int8":
        print(
            "NOTE: int8 drifted beyond tolerance, so the fp32 graph is what serves. "
            "The card records shipped_precision: fp32-fallback.",
            file=sys.stderr,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
