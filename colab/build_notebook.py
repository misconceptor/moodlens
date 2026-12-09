"""Generate ``colab/moodlens_train.ipynb`` from source.

The notebook is a build artifact: keeping it generated means the cell contents are
reviewable as Python in a diff instead of as hand-edited JSON, and the runbook in
``colab/README.md`` cannot drift from it.

    python3 colab/build_notebook.py && make bundle
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "colab" / "moodlens_train.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


CELLS = [
    md(
        """# MoodLens — train the transformer (W3)

Runtime → **Change runtime type → T4 GPU**, then run every cell top to bottom.

This is also the **retrain** path: the only thing that changes between "train once" and
"retrain after the study" is the flag line in cell 6.

~20–35 minutes with the flags in cell 6 (5 epochs, dynamic padding, fp16). What this
produces: `training/artifacts/` containing the float
checkpoint, the ONNX graph (int8, or fp32 with `shipped_precision: fp32-fallback`),
calibration, thresholds and a run report with versions + git SHA. Download the zip
at the end and hand it back — every number in the report is recomputed locally from
that artifact, never copied out of here.
"""
    ),
    code(
        """# 1. Is there actually a GPU?
!nvidia-smi -L || echo 'NO GPU — training will crawl on CPU. Stop and set Runtime -> T4.'
import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
"""
    ),
    code(
        """# 2. Deps. Colab ships torch; these are the versions the artifact contract pins.
#    onnxscript is required by torch 2.x's ONNX exporter.
#
#    EXPECTED pip advisory: huggingface-hub gets downgraded below 1.0, so gradio /
#    diffusers / gradio-client in Colab's image complain. We never import them, and
#    transformers 4.x itself requires huggingface-hub<1.0. Cell 4 proves the stack we
#    actually use still works — treat that as the verdict, not this warning.
!pip install -q "transformers>=4.40,<5" "onnx>=1.15" "onnxruntime>=1.17" onnxscript
"""
    ),
    code(
        """# 3. Upload dist/moodlens-code.zip (repo snapshot), then unpack it.
from google.colab import files
uploaded = files.upload()          # choose moodlens-code.zip
name = next(iter(uploaded))
!mkdir -p /content/moodlens && unzip -q -o "$name" -d /content/moodlens
%cd /content/moodlens
!ls
"""
    ),
    code(
        """# 4. Sanity: label order, deps, and the decisive check — actually load the backbone.
#    This is the cell that settles whether the pip advisory in cell 2 mattered.
!python -c "import sys; sys.path.insert(0,'backend'); from app.mapping.labels import EMOTIONS; print(len(EMOTIONS), EMOTIONS[:3], EMOTIONS[-1])"
!python -c "import transformers, onnx, onnxruntime, onnxscript; print('deps ok')"
!python -c "from transformers import AutoTokenizer, AutoModel; t = AutoTokenizer.from_pretrained('distilroberta-base'); m = AutoModel.from_pretrained('distilroberta-base'); print('hub+tokenizers ok, hidden =', m.config.hidden_size)"
!sed -n '1,40p' training/configs/train.yaml
"""
    ),
    code(
        """# 5. Data: downloads the official GoEmotions split (7 MB), builds JSONL + stats.
!python training/prepare_data.py
"""
    ),
    code(
        """# 6. Train. 5 epochs — dev macro-F1 was still climbing when the 3-epoch run stopped
#    (0.376 -> 0.392 -> 0.404), so the last epoch was the cheapest accuracy in the project.
#    --dynamic-padding pads per batch instead of to 128 (measured 1.86x throughput);
#    --amp is fp16 autocast, CUDA only. Together: ~20-35 min on a T4.
#    The log prints ex/s and an ETA every 50 steps; if the first line says device=cpu, stop.
!python training/train.py --device cuda --epochs 5 --dynamic-padding --amp
"""
    ),
    code(
        """# 7. Calibrate. Thresholds + one temperature, then per-label isotonic curves —
#    isotonic SUPERSEDES temperature and is what actually serves (ECE 0.113 -> 0.006),
#    so skipping the second command would quietly regress the deployed model.
!python training/calibrate.py
!python training/calibrate_isotonic.py --write
"""
    ),
    code(
        """# 8. Export to ONNX (int8 with an fp32 fallback) + the torch<->onnx parity gate.
#    A non-zero exit here is information, not a crash: read the parity numbers.
!python training/export_onnx.py
"""
    ),
    code(
        """# 9. Show what was produced, then zip and download it.
!ls -la training/artifacts
!cat training/artifacts/parity.json || true
!cat training/artifacts/card.json || true

!cd /content/moodlens && zip -qr /content/moodlens-artifacts.zip training/artifacts -x 'training/artifacts/b2/*'
import os
print('zip size MB', round(os.path.getsize('/content/moodlens-artifacts.zip') / 1e6, 1))
from google.colab import files
files.download('/content/moodlens-artifacts.zip')
"""
    ),
    md(
        """## If something goes wrong

| symptom | fix |
|---|---|
| `NO GPU` in cell 1 | Runtime → Change runtime type → T4 GPU, then Runtime → Restart |
| CUDA out of memory | keep the flags and add `--batch-size 8` to cell 6 — batch size does not change the maths |
| `ex/s` far below 200 | you are on CPU, or `--dynamic-padding --amp` got dropped from cell 6; the first log line shows `device=cuda` or `device=cpu` |
| `amp` errors out | it is CUDA-only; on a CPU runtime remove `--amp` and accept the slower run |
| `isotonic.json` missing from the cell 9 listing | cell 7 did not finish; rerun it — without it the app silently falls back to temperature (ECE 0.113 instead of 0.006) |
| parity over tolerance | keep going — the exporter ships fp32 and records `shipped_precision`; report it, do not hide it |
| session died mid-run | artifacts are rewritten every epoch, but they die with the runtime — rerun from cell 5 |

**Reduced-budget fallback** (if no T4 is available): run cell 6 as
`!python training/train.py --device cuda --epochs 1 --limit 15000` and say so — the
model card has to state the budget next to the number.
"""
    ),
]


def main() -> int:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size} bytes, {len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
