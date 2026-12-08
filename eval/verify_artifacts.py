"""Verify an artifact bundle locally — "never trust a remote export".

The Colab run produced the weights; this script decides what we actually ship:

* **parity** — every ONNX graph against the torch checkpoint, on the same texts, so
  a quantisation that wrecks probabilities is caught before it reaches a report;
* **latency** — p50/p95/p99 end-to-end through the graph, against the §2 target
  (p95 ≤ 120 ms on 4 vCPU);
* **size** — what each precision costs on disk.

It can also rebuild the int8 candidate under a different quantisation scope, which
is how the "quantise only MatMul" theory gets settled by measurement instead of
reputation.

    python eval/verify_artifacts.py
    python eval/verify_artifacts.py --quant-scope matmul --report eval/reports/artifact_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"
TORCH_DIR = ARTIFACT_DIR / "torch"
DATA_DIR = REPO_ROOT / "training" / "data"
SAMPLES = 16
LATENCY_SAMPLE = 200


def texts_for(count: int) -> list[str]:
    path = DATA_DIR / "test.jsonl"
    if not path.exists():
        return ["I love this so much, it's amazing!"] * count
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
    ][:count]
    return [row["text"] for row in rows]


def latency(
    onnx_path: Path, tokenizer, max_len: int, texts: list[str], threads: int = 0
) -> dict:
    """End-to-end per-request latency: tokenise + run the graph.

    ``threads=4`` approximates the spec's "4 vCPU" target; ``threads=0`` uses every
    core, which flatters the number and is not what §2 asks for.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_names = [item.name for item in session.get_inputs()]
    timings: list[float] = []

    for text in texts:
        started = time.perf_counter()
        encoded = tokenizer(
            text, return_tensors="np", truncation=True, max_length=max_len, padding="max_length"
        )
        feeds = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        session.run(None, feeds)
        timings.append((time.perf_counter() - started) * 1000.0)

    array = np.sort(np.array(timings))
    return {
        "p50_ms": round(float(np.percentile(array, 50)), 2),
        "p95_ms": round(float(np.percentile(array, 95)), 2),
        "p99_ms": round(float(np.percentile(array, 99)), 2),
        "examples": len(timings),
        "threads": threads or "all",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--latency-sample", type=int, default=LATENCY_SAMPLE)
    parser.add_argument(
        "--quant-scope",
        choices=("all", "matmul", "skip"),
        default="skip",
        help="also build a fresh int8 candidate under this scope",
    )
    parser.add_argument("--threads", type=int, default=0, help="0 = all cores; 4 approximates 4 vCPU")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    import onnxruntime  # noqa: F401
    import torch
    import transformers
    from app.ml.torch_model import load_checkpoint

    from training.export_onnx import OPSET, parity, quantize_int8

    model, tokenizer, meta = load_checkpoint(TORCH_DIR)
    max_len = int(meta.get("max_len", 128))
    texts = texts_for(args.samples)
    latency_texts = texts_for(args.latency_sample)
    print(f"torch checkpoint: {meta.get('backbone')} (max_len {max_len})")

    candidates: dict[str, Path] = {}
    for name, path in (
        ("fp32", ARTIFACT_DIR / "model_fp32.onnx"),
        ("int8-all", ARTIFACT_DIR / "model_int8.onnx"),
    ):
        if path.exists():
            candidates[name] = path

    if args.quant_scope != "skip":
        fp32 = ARTIFACT_DIR / "model_fp32.onnx"
        if not fp32.exists():
            raise SystemExit("model_fp32.onnx is missing — cannot re-quantise")
        rebuilt = ARTIFACT_DIR / f"model_int8_{args.quant_scope}.onnx"
        print(f"building int8 candidate with scope={args.quant_scope}…")
        quantize_int8(fp32, rebuilt, args.quant_scope)
        candidates[f"int8-{args.quant_scope}"] = rebuilt

    results: dict[str, dict] = {}
    for name, path in candidates.items():
        checks = parity(model, tokenizer, max_len, path, texts)
        timing = latency(path, tokenizer, max_len, latency_texts, args.threads)
        results[name] = {
            **checks,
            **timing,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 1),
            "within_tolerance": checks["max_abs_prob_delta"] <= args.tolerance,
        }
        print(
            f"  {name:14s} |Δprob| {checks['max_abs_prob_delta']:.4f} "
            f"top-1 {checks['top1_agreement']:.2f} | p95 {timing['p95_ms']:.1f} ms "
            f"| {results[name]['size_mb']:.1f} MB "
            f"{'OK' if results[name]['within_tolerance'] else 'OVER TOLERANCE'}"
        )

    payload = {
        "tolerance": args.tolerance,
        "opset": OPSET,
        "samples": args.samples,
        "latency_sample": args.latency_sample,
        "latency_threads": args.threads or "all",
        "backbone": meta.get("backbone"),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "candidates": results,
    }
    if args.report:
        report_path = args.report if args.report.is_absolute() else (REPO_ROOT / args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"report: {report_path.relative_to(REPO_ROOT)}")

    usable = [name for name, row in results.items() if row["within_tolerance"]]
    if not usable:
        print("no candidate holds the parity tolerance — do not ship", file=sys.stderr)
        return 1
    best = min(usable, key=lambda name: results[name]["size_mb"])
    print(f"\nshippable: {', '.join(usable)} -> smallest is {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
