"""Find which op group is responsible for the int8 probability drift.

Not part of the pipeline yet — this is the experiment that decides what the
exporter should do. Measures max |Δprob| and top-1 agreement for several
quantisation recipes against the torch checkpoint.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

REPO = Path("/home/artsiomh/deep/moodlens")
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))

from app.ml.torch_model import load_checkpoint  # noqa: E402

from training.export_onnx import parity  # noqa: E402

ART = REPO / "training" / "artifacts"
FP32 = ART / "model.onnx"


def head_nodes(path: Path) -> list[str]:
    model = onnx.load(str(path))
    inits = {i.name: i for i in model.graph.initializer}
    names = []
    for node in model.graph.node:
        if node.op_type in {"MatMul", "Gemm"}:
            for inp in node.input[1:2]:
                init = inits.get(inp)
                if init is not None and len(init.dims) == 2 and init.dims[0] in (28, 2):
                    names.append(node.name)
    return names


def embed_nodes(path: Path) -> list[str]:
    model = onnx.load(str(path))
    inits = {i.name: i for i in model.graph.initializer}
    names = []
    for node in model.graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] in inits:
            names.append(node.name)
    return names


def main() -> int:
    model, tokenizer, meta = load_checkpoint(ART / "torch")
    max_len = int(meta.get("max_len", 128))
    rows = [
        json.loads(line)
        for line in (REPO / "training" / "data" / "test.jsonl").read_text().splitlines()[:16]
    ]
    texts = [row["text"] for row in rows]

    heads = head_nodes(FP32)
    embeds = embed_nodes(FP32)
    print(f"head nodes: {heads}")
    print(f"embedding Gather nodes: {len(embeds)}")

    recipes = {
        "all": {},
        "exclude-head": {"nodes_to_exclude": heads},
        "exclude-embed": {"nodes_to_exclude": embeds},
        "exclude-head+embed": {"nodes_to_exclude": heads + embeds},
        "matmul-perchannel": {
            "per_channel": True,
            "op_types_to_quantize": ["MatMul"],
            "extra_options": {"MatMulConstBOnly": True},
        },
    }

    results = {}
    for name, kwargs in recipes.items():
        target = ART / f"_exp_{name.replace('+', '_')}.onnx"
        quantize_dynamic(
            model_input=str(FP32),
            model_output=str(target),
            weight_type=QuantType.QInt8,
            **kwargs,
        )
        checks = parity(model, tokenizer, max_len, target, texts)
        size = target.stat().st_size / (1024 * 1024)
        results[name] = {**checks, "size_mb": round(size, 1)}
        print(
            f"  {name:20s} |Δprob| {checks['max_abs_prob_delta']:.4f} "
            f"top-1 {checks['top1_agreement']:.2f} | {size:.1f} MB"
        )
        target.unlink()

    (ART / "_quant_experiment.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
