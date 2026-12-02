# training/ — artifact contract

**Nothing here trains yet.** This directory defines the *contract* the backend
already reads, so the transformer work in weeks 2–4 is additive: drop the files
in, restart, and `/health` flips from `degraded: true` to `ok` with no code
change.

## Files the backend looks for

| Path | Required | Read by | Effect |
|---|---|---|---|
| `artifacts/model.onnx` | **yes** (for the transformer path) | `ml/predictor.py` | if absent → B1 fallback, `degraded: true` |
| `artifacts/tokenizer.json`, `tokenizer_config.json`, `vocab.json`/`merges.txt` | yes | `AutoTokenizer.from_pretrained(artifacts_dir)` | tokenization |
| `artifacts/thresholds.json` | no | `_load_thresholds` | per-label decision thresholds, defaults 0.5, reported by `/model-info` |
| `artifacts/calibration.json` | no | `_load_temperature` | `{"temperature": 1.37}`, defaults 1.0 |
| `artifacts/card.json` | no | (report generation) | model card metadata for the eval report |
| `artifacts/torch/` | no | `ml/explainer.py` | float checkpoint; enables integrated gradients |

Missing `thresholds.json` or `calibration.json` degrade *quietly but visibly*:
`/model-info` shows `temperature: 1.0` and `0.5` thresholds, so a claim of
calibration can always be checked against a file.

## ONNX I/O contract

Inputs (names as exported by `optimum`/`torch.onnx.export`):

- `input_ids`: `int64[1, seq]`
- `attention_mask`: `int64[1, seq]`
- `token_type_ids`: optional, passed only when the graph declares it

Outputs, **in this order**:

1. `logits`: `float32[1, 28]` — label order is `app/mapping/labels.py::EMOTIONS`
2. `vad`: `float32[1, 2]` — `[valence, arousal]`, already scaled by `tanh` / sigmoid

If the order or shapes differ, `OnnxPredictor.predict` raises rather than guessing.

## Hyperparameters (spec §3.3)

See `configs/train.yaml`. Summary: `distilroberta-base`, lr 2e-5, AdamW, 3
epochs, batch 16, max_len 128, seed 42, 10% linear warmup, weight decay 0.01,
`BCEWithLogitsLoss` with `pos_weight` from inverse label frequency, plus
`SmoothL1 * 0.3` on the valence/arousal head.

## Scripts to write (in order)

1. `prepare_data.py` — GoEmotions download, label matrix, NRC-VAD aggregation
2. `train.py` — two-head model, dev macro-F1 + Pearson r selection
3. `calibrate.py` — per-label thresholds (max F1 on dev), temperature scaling,
   ECE before/after
4. `export_onnx.py` — dynamic int8 quantization, parity check against torch
   (max |Δprob| ≤ 1e-2), also writes `torch/` for the explainer
5. `evaluate.py` — GoEmotions test metrics, B1/B2/B3 comparison table, bias probe

`eval/golden_set.py` already supports `--artifacts PATH`, so the regression gate
will use the transformer automatically once `artifacts/model.onnx` exists.
