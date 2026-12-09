# Colab runbook (W3)

Training the transformer on a free Colab T4. Kaggle was the first choice, but its
phone verification would not accept the number — Colab needs only a Google account
and, unlike Kaggle datasets, needs no upload step at all because the notebook can
download GoEmotions itself.

**The rule that does not change:** Colab produces the *artifact*; every number that
goes into `eval/reports/` is recomputed locally from that artifact. Nothing is
copied out of a notebook into a report.

## Files

| file | what it is |
|---|---|
| `colab/moodlens_train.ipynb` | the notebook — **generated**, do not hand-edit |
| `colab/build_notebook.py` | its source (reviewable as Python in a diff) |
| `dist/moodlens-code.zip` | repo snapshot to upload (~170 KB) |

Regenerate both with `make bundle`.

## Your steps (~15 min, mostly waiting)

1. Open <https://colab.research.google.com> → **File → Upload notebook** → pick
   `colab/moodlens_train.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Run cell 1: it must print a GPU line and `cuda True`. If not, stop here.
4. Run cell 2 (installs pinned deps, ~40 s).
5. Run cell 3 and choose `dist/moodlens-code.zip` when it prompts.
6. Run cells 4 → 8. Cell 6 is the training run — it now carries the retrain flags
   (`--epochs 5 --dynamic-padding --amp`); the log prints `ex/s` and an ETA every
   50 steps. On a T4 expect roughly 20–35 min for 5 epochs. Drop `--amp` only if the
   runtime turns out to be CPU-only.
7. Run cell 9: it prints the artifact listing, `parity.json`, `card.json`, then
   downloads `moodlens-artifacts.zip` (~50–90 MB for distilroberta int8; ~330 MB if
   the fp32 fallback shipped).
8. Drop that zip at `dist/moodlens-artifacts.zip` in the repo and say so.

## What happens locally afterwards

1. Unpack into `training/artifacts/`. The zip must contain `model.onnx`, the tokenizer,
   `thresholds.json`, `calibration.json`, **`isotonic.json`** (per-label curves — without
   it the app silently falls back to temperature and ECE goes from 0.006 to 0.113),
   `card.json`, `parity.json` and `torch/`.
2. Re-run the parity check locally — a remote export is never trusted.
3. `python eval/evaluate.py` grows a **B3 row** next to B1 0.318 / B2 0.449.
4. `python eval/golden_set.py --artifacts training/artifacts`.
5. Boot the API: `/health` flips `degraded: true → ok`, `/model-info` reports the
   artifact's own version, and the Studio page renders the real model.
6. Model card updated with the measured B3 numbers, the training budget, and the
   fact that training ran on Colab under a pinned environment.

## Known sharp edges (found during the local smoke run)

- **`calibrate.py` needs the device explicitly.** The first Colab run collected dev/test
  logits on CPU because the script loaded the checkpoint and never moved it — 10k
  sequences on 2 cores, ~30 minutes, with no progress output so it looked hung. Fixed:
  `--device auto` (default), batch 128, and a progress line every 40 batches. The same
  class of bug is why `train.py` prints `device=` in its first line.
- **Throughput: measured, then fixed behind flags.** The first run did 85 ex/s on a T4
  because `EmotionDataset` padded every example to `max_length=128` and trained in fp32.
  Dynamic per-batch padding is now available (`--dynamic-padding`) and measured on the
  CPU smoke run at **488 ex/s vs 263 ex/s** — 1.86× with identical dev metrics
  (0.0757 vs 0.0760 macro-F1), because only padding shrinks, not the maths. `--amp` adds
  fp16 autocast + grad scaling on CUDA. Both default to **off** so the shipped artifact
  remains reproducible from the code that produced it (D33); a re-run with
  `--dynamic-padding --amp` should land near 3–4 min/epoch, and its report will say so.
- **A pip advisory about `huggingface-hub` vs `gradio`/`diffusers` is expected and
  harmless.** Colab's image ships those UI libraries, which now want
  `huggingface-hub>=1.x`; `transformers 4.x` requires `<1.0`, so installing it
  downgrades the hub and pip reports the conflict. Nothing in this project imports
  gradio or diffusers. The decisive test is cell 4, which loads the actual backbone —
  if that prints `hub+tokenizers ok, hidden = 768`, the advisory did not matter.
- **int8 can miss the parity gate.** On a toy model, dynamic int8 drifted 0.073 in
  probability (top-1 agreement 0.88) while fp32 matched torch exactly (0.000000,
  top-1 1.00). The exporter therefore ships fp32 and records
  `shipped_precision: fp32-fallback` rather than shipping a lossy graph while
  claiming "int8". Expect a much smaller drift on a trained 768-hidden model, but
  the number is measured, not assumed.
- **torch 2.x needs `onnxscript`** for `torch.onnx.export`; without it the export
  fails with `ModuleNotFoundError`. The notebook installs it.
- **The exporter externalises weights by default** (`model_fp32.onnx.data`), which
  makes the artifact two files and the reported size wrong; `inline_external_data()`
  folds them back into one file.
- **`model_version` comes from the artifact's `card.json`**, not from settings, so a
  toy backbone can never serve under a "distilroberta" label.
