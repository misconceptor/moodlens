# MoodLens — one-page summary

**Paste text, watch a face feel it.** A web app that estimates the emotions a piece of
English text reads as, shows the top emoji, and drives a continuously animated SVG face
from the result. Deep details: [`eval/reports/REPORT.md`](../eval/reports/REPORT.md);
every decision: [`docs/DECISIONS.md`](DECISIONS.md).

> Estimated from text. Not a measurement of a person's feelings, not a diagnosis.

## What is live

| piece | state |
|---|---|
| model in service | `distilroberta-base-goemotions-v1`, ONNX fp32, 311 MB |
| fallback when artifacts are missing | `vader-baseline-b1`, in-image, 0 MB, marks every response `degraded: true` |
| API | FastAPI: analyze, SSE arc stream, feedback, model-info, history, health, guardrail |
| UI | Studio (live analysis), Arc (sentence timeline + scrubber), Journal (week aggregate), About (model card) |
| safety | crisis-phrase guardrail before inference: no emoji, no face, no stored text |
| explanations | 32-step integrated gradients, on demand (~2 s) |
| container | 1.42 GB image, 3 s cold start, verified |

## The numbers (GoEmotions test split, 5,427 examples)

| model | macro-F1 | micro-F1 | calibration (ECE) | p95 latency | size |
|---|---|---|---|---|---|
| B1 lexicon | 0.318 | 0.373 | 0.250 | 0.1 ms | 0 MB |
| B2 tf-idf + logreg | 0.449 | 0.523 | **0.054** | 3.4 ms | 12 MB |
| **B3 transformer (shipped)** | **0.526** | **0.591** | **0.006** | 45.5 ms @4 threads | 311 MB |

Target from the plan: p95 ≤ 120 ms on 4 vCPU → **measured 45.5 ms**. Measured on this
machine's 16 threads and on 4 threads, tokenisation included. The figure is load-sensitive:
the same artifact re-measured while the machine was busy gave 58.9 ms at 4 threads and
18.0 ms warm, and 13.1 ms inside the container idle — the budget holds in every case, but a
latency number is only a measurement together with its conditions (REPORT §6).

## Five things worth knowing (all measured, all written down)

1. **The best model was the worst-calibrated — and per-label isotonic fixed it.** Raw
   B3 had ECE 0.113 against B2's 0.054: better ranking, worse probabilities. One
   temperature barely helped (0.113); isotonic regression per label took it to
   **0.006** with macro-F1 unchanged. Fitted on dev, curves shipped in the artifact.
2. **int8 was rejected by our own gate.** Five quantisation recipes drifted 0.12–0.16
   in probability against a 0.01 tolerance. Ranking survived, probabilities did not — so
   fp32 ships. A gate caught it; without the gate it would have shipped as "int8".
3. **The abstention state was decorative until the calibration was fixed.** Before it,
   nothing in a 400-row pool fell under 0.35. After isotonic, **6.5% of test items**
   abstain and the neutral tilted-head panel actually appears (verified in the UI).
   Gibberish still comes back confident (`asdf qwer` → neutral 0.96), so an explicit
   out-of-domain signal is still missing — that is the remaining gap, not the threshold.
4. **Register is what breaks the model**, not dialect or gender. Formal/casual rewrites
   of the same sentiment change B3's top label 30% of the time; respellings ("dis",
   "dat") and an "As a woman…" clause barely move it. n = 10, so read it as a tripwire.
5. **The 40-sentence regression fixture cannot rank models.** B1 and B3 both score 95%
   on it (B3 was 92.5% before calibration), while B3 beats B1 by +0.206 on real data.
   The fixture was written around B1's cue list, so the gate refuses cross-scorer
   comparisons instead of crying regression.

## Run it

```bash
cd /home/artsiomh/deep/moodlens
make run                      # API on :8000, docs at /docs
cd frontend && npm run dev    # UI on :5173 → open http://localhost:5173/#/studio
make test                     # 129 tests
make eval B3=1                # three-way baseline table
make verify                   # artifact parity + latency
```

Container: `make docker-up` (needs `training/artifacts/model.onnx` present).
Training on a fresh machine: `make data` → `make baseline`; the transformer needs
`colab/README.md` (one Colab T4 session, 26 min).

## Repo map

```
backend/app/      FastAPI app, analysis composition, mapping YAMLs, guardrail, SQLite store
backend/tests/    129 tests: mapping data, guardrail, composition, HTTP, SSE, store, metrics
training/         data pipeline, B2 baseline, W3 transformer, calibration, ONNX export
eval/             shared metrics, B1/B2/B3 report, artifact verification, bias probe, study pack
frontend/         React + Vite: Studio, Arc, Journal, About; SVG face rig
colab/            notebook (generated) + runbook for the GPU session
docs/             MODEL_CARD.md, DECISIONS.md (44 entries), this summary
```

## Bugs found and fixed while building (kept as a record, not hidden)

| bug | how it was found | fix |
|---|---|---|
| face smiled at bad news | looking at a rendered screenshot | archetype collapse by max, not sum |
| calibration ran on CPU for 30 min | Colab hang with no output | explicit `--device`, progress logging |
| `/health` claimed int8 while serving fp32 | reading `/health` after export | precision read from the artifact card |
| exported ONNX had weights in a sidecar file | size report said 0.02 MB | inline external data |
| smoke run overwrote the shipped checkpoint | md5 check before/after | `--artifacts-dir`, smoke writes to `/tmp` |
| image 2.96 GB | `docker history` | reorder `chown`, drop duplicate graphs |
| 326 MB temp file committed | `.git` size | purged from history, `.gitignore` fixed |
| golden-set gate cried "regression" | running it against B3 | gate skips cross-scorer comparisons |

## Not done, not claimed

- ~~**Human study**~~ — **run twice, negative both times.** Round 1: 9 raters × 30 items,
  endorsement 0.681, **κ 0.138**. Round 2 (fresh items, 5 raters): endorsement **0.873**, κ
  **0.127**. Endorsement moved 19 points; κ did not move — so the number people quote measures
  politeness, not the face. Round 2 also tested the automated FACS proxy as a cheaper substitute:
  it failed (suspect items were endorsed *more* consistently, 0.911 vs 0.857), so the proxy stays
  a geometry regression gate. The abstention pose finally got four data points
  (0.60/1.00/0.60/0.40). See REPORT §8, §8f, D52–D55.
- ~~**Per-label calibration**~~ — **done** (`training/calibrate_isotonic.py`): ECE 0.113 →
  0.006, abstention revived.
- ~~**Out-of-domain signal**~~ — **done**, after four failures (`eval/ood_probe.py`,
  `eval/ood_embedding_probe.py`): unk-ratio, entropy, Mahalanobis (AUROC 0.63) and kNN
  (0.29, below chance) all invert for the same reason — emotionless text sits near
  `neutral`, the dominant class in the middle of the distribution. A character 4-gram LM
  scored against the train corpus works (**AUROC 0.999 gibberish / 1.000 Cyrillic / 0.999
  structured / 0.987 code**, threshold 3.358 at a 2% dev false-alarm rate, 0/40 golden-set
  sentences flagged) and ships as `ood_lm.json` (0.5 MB). It misses word salad, and it
  flags rather than rewrites: `asdf qwer zxcv` returns `confident, neutral 0.959,
  flagged: true`. See REPORT §8d, D50.
- **int8 / fp16 serving** — meets size goals only if a recipe passes parity.
- **More epochs** — dev F1 was still climbing at epoch 3 (0.376 → 0.392 → 0.404).
- No claim of fairness from a 10-sentence probe, no claim of calibration, no claim that
  the app measures feelings.
