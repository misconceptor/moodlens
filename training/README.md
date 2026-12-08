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

## Scripts

| Script | State |
|---|---|
| `prepare_data.py` | **done** — downloads the official split, detects the TSV layout, writes JSONL + `stats.json` (per-label counts → `pos_weight`) |
| `baselines.py` | **done** — B2 (tf-idf + 28 logistic regressions), dev-tuned thresholds, metrics, artifact |
| `train.py` | not yet — W3 (two-head distilroberta) |
| `calibrate.py` | **done** — per-label thresholds + temperature, ECE before/after |
| `calibrate_isotonic.py` | **done** — per-label isotonic curves; supersedes temperature (ECE 0.113 → 0.006) and is what serves |
| `export_ood_lm.py` | **done** — character 4-gram LM over the train split + dev-calibrated threshold, shipped as `artifacts/ood_lm.json` (0.5 MB) |
| `export_onnx.py` | not yet — W4 (dynamic int8, parity check, `torch/` for the explainer) |
| `evaluate.py` | **partly** — `eval/evaluate.py` compares B1 vs B2; B3 rows arrive in W4 |

```bash
python training/prepare_data.py     # ~7 MB download, 30 s
python training/baselines.py        # ~3 min on 4 cores, writes 12 MB joblib
python eval/evaluate.py             # writes eval/reports/baselines.{md,json}
```

Data lives in `training/data/` and fitted baselines in
`training/artifacts/b2/`; both are gitignored and rebuilt by the commands above.
The small JSON/MD reports *are* committed, because the README quotes them.

## Current numbers (official GoEmotions split)

| baseline | macro-F1 | micro-F1 | ECE | p95 | size |
|---|---|---|---|---|---|
| B1 lexicon | 0.318 | 0.373 | 0.250 | 0.1 ms | 0.0 MB |
| B2 tf-idf + LR | 0.449 | 0.523 | **0.054** | 3.4 ms | 12.4 MB |
| B3 distilroberta (fp32 onnx) | **0.524** | **0.589** | 0.113 | 26.8 ms (45.5 ms at 4 threads) | 311.1 MB |

B3 cleared the bar (+0.075 macro-F1 over B2) but **lost on calibration** (ECE 0.113 vs
0.054) and its int8 export failed the parity gate (0.162 max |Δprob|), so the fp32 graph
ships. Training ran on a Colab T4: 3 epochs, 26 min, 85 ex/s, dev macro-F1 still rising
at epoch 3 (0.376 → 0.392 → 0.404 at a 0.5 cutoff) — more epochs would likely help.
