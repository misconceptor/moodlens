# MoodLens

**Paste text, watch a face feel it.**

Text goes in. Out comes: a ranked emotion estimate with confidences, an emoji
(plus two alternates), a valence/arousal pair, and a 12-parameter animated SVG
face that reacts continuously instead of switching between poses.

> **Estimated from text. Not a measurement of a person's feelings, not a diagnosis.**

---

## Status (read this first)

This repository is **the working skeleton of the plan in `info.md`**, not the
finished product. Being precise about what exists:

| Piece | State |
|---|---|
| FastAPI app, all §6 endpoints, SSE arc stream | **working** |
| 28-label mapping, 7 archetypes, 12-param face rig, emoji table | **working, validated at boot** |
| Calibrated abstention ("this text is ambiguous") | **working** — 6.5% of GoEmotions test items abstain after isotonic calibration |
| Out-of-domain flag ("this text is unlike my training data") | **working** — char 4-gram LM, AUROC 0.999 gibberish / 1.000 Cyrillic / 0.998 structured at a 2% false-alarm rate; misses word salad; flags without rewriting the prediction (REPORT §8d) |
| Crisis guardrail + supportive panel | **working** |
| SQLite store, session history, 30-day retention job, feedback | **working** |
| Token-attribution explanations | **working**, integrated gradients on the real model |
| B1 baseline (VADER → 28 labels) | **working**, also the runtime fallback — macro-F1 **0.318** |
| B2 (TF-IDF + logreg) | **working** — macro-F1 **0.449**, micro-F1 0.523, ECE **0.054** |
| B3 distilroberta, two heads | **working and serving** — macro-F1 **0.526**, micro-F1 0.591, ECE **0.006** |
| GoEmotions data pipeline | **working** — 43,410 / 5,426 / 5,427 |
| ONNX export + parity gate | **working** — fp32 matches torch exactly; int8 rejected at 0.162 drift |
| Frontend (React/Vite) | working: Studio, Arc, Journal, About — served by the real model |
| Eval report, human study | report done (`eval/reports/REPORT.md`); study **run twice, negative both times** — round 1 κ 0.138 (endorsement 0.681), round 2 κ 0.127 (endorsement 0.873), so neither endorsement figure describes the face (REPORT §8, §8f, D52–D55) |

The transformer artifacts ship in `training/artifacts/`, so `/health` reports
`status: "ok"`, `precision: "fp32-fallback"` and the artifact's own version
string. Delete the artifacts and the same build degrades to B1 with
`degraded: true` on every response — that path is still tested.

---

## How it works (primer, in Russian)

[`docs/PRIMER.md`](docs/PRIMER.md) walks the whole path — text → guardrail → model →
calibration → abstention/OOD → emoji → face → UI, with the real numbers and the
places it breaks. Start there if you want to understand the project rather than run it.

## Quickstart — from a clean clone

Requirements: Python ≥ 3.11 and `make`; Node 20 for the UI; Docker only for the one-container path.

```bash
git clone https://github.com/misconceptor/moodlens.git && cd moodlens
make install                              # .venv + dev dependencies
.venv/bin/pip install -e ".[serve-onnx]"  # adds onnxruntime + transformers (the real model)
make data                                 # optional: 7 MB GoEmotions, needed only for training/eval
```

**Two processes, two ports** — the API never serves the UI outside Docker:

```bash
make run                                  # API → http://localhost:8000/docs
cd frontend && npm ci && npm run dev       # UI  → http://localhost:5173  (proxies /api)
```

Without `make` it is the same thing:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,serve-onnx]"
.venv/bin/python -m uvicorn app.main:app --app-dir backend --port 8000
```

**No artifacts? The app still runs** — on the B1 lexicon, and it says so in `/health`
(`degraded: true`, `fallback_reason: artifacts-missing`) and in every response
(`model_version: vader-baseline-b1`). The trained model is 640 MB and is not in git. Pick one:

```bash
# (a) restore from a Colab run: unpack so that training/artifacts/model.onnx exists
unzip -q moodlens-artifacts.zip -d /tmp/newart && cp -r /tmp/newart/training/artifacts/* training/artifacts/
make ood        # the OOD LM is not in the artifact zip; without it /health shows ood.available=false
make verify     # ONNX↔torch parity + latency for whatever sits in training/artifacts

# (b) train from scratch: GPU only — see colab/README.md
make bundle     # -> dist/moodlens-code.zip + colab/moodlens_train.ipynb

# (c) two-minute toy model, to prove the training chain works (writes to /tmp, never to artifacts)
make smoke
```

After (a) or (b): restart the API, and `/health` flips to `status: ok`, `predictor.kind: onnx`,
`calibration: isotonic`.

**All four pages on one port** — the SPA is compiled by a Node stage and served by FastAPI from
`/`, so there is no nginx and no second container:

```bash
make docker-up     # UI + API on http://localhost:8000   (builds even without artifacts)
make docker-down
```

**Tests** — `make test` (219 backend + eval), `make test-web` (10, needs `npm ci`).

Health, then one analysis. This is the **first run without artifacts** — the B1 fallback answers,
which is why `degraded` is true and the version is the lexicon's, not the transformer's:

```bash
curl -s localhost:8000/api/v1/health
curl -s -X POST localhost:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"text":"I love this so much, it is amazing!"}' | python -m json.tool
```

```jsonc
{
  "model_version": "vader-baseline-b1",
  "mapping_version": "emoji:1.0.0+face:1.0.0",
  "degraded": true,
  "state": "confident",
  "emotions": [{"label": "love", "prob": 0.965}, ...],
  "vad": {"valence": 0.777, "arousal": 0.76},
  "emojis": [{"char": "❤️", "name": "red heart", "score": 0.965, "label": "love"}, ...],
  "face": {"brow_inner_raise": 0.3, "mouth_corner": 1.0, "blink_rate": 4.4, ...},
  "explanation": [{"token": "love", "weight": 0.858}, ...]
}
```

Crisis text short-circuits everything:

```bash
curl -s -X POST localhost:8000/api/v1/analyze -H 'Content-Type: application/json' \
  -d '{"text":"I want to die"}' | python -m json.tool
# -> state: "guardrail", emotions: [], emojis: [], support: {message, resources[]}
```

---

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/analyze` | one text → emotions, emoji, face, explanation |
| POST | `/api/v1/analyze/stream` | paragraph → SSE, one `sentence` event each + `done` |
| POST | `/api/v1/feedback` | verdict `correct`/`wrong` + optional corrected label |
| POST | `/api/v1/guardrail` | internal crisis check |
| GET | `/api/v1/model-info` | versions, labels, thresholds, full mapping table, model card |
| GET | `/api/v1/history` | last N analyses for this session (`?include_text=true` opt-in) |
| GET | `/api/v1/health` | status, `degraded`, uptime, predictor details |
| GET | `/openapi.json`, `/docs` | schema and interactive docs |

Session scoping: `X-Session-Id` header, else the `moodlens_session` cookie, else a
freshly minted UUID. Not authentication — it exists so `/history` works without
accounts.

Errors: `422` validation, `429` rate limit (30/min per session, `Retry-After`
set), `404` feedback for an unknown prediction.

---

## Layout

```
backend/app/
  main.py                 FastAPI factory, boot order, retention task
  state.py                container, session id, in-process rate limiter
  analysis.py             text -> full result (only place the pieces meet)
  api/                    analyze, feedback, meta routes + pydantic schemas
  ml/
    lexicon_fallback.py   B1: VADER thresholded to 28 labels (+ bundled mini-lexicon)
    predictor.py          ONNX-or-lexicon selection, never fatal
    explainer.py          integrated gradients (needs the float checkpoint)
  mapping/
    labels.py             28 labels, 27->7 collapse, YAML validation
    face.py               blend archetypes, modulate by valence/arousal
    emotions_to_emoji.yaml  28 entries, primary + 2 alternates + rationale
    emotions_to_face.yaml   7 archetypes x 12 rig params
  safety/                 crisis-phrase guardrail + YAML rules
  store/                  SQLAlchemy models + repository
backend/tests/            129 tests: mapping, guardrail, composition, HTTP, store, W2 pipeline
training/
  prepare_data.py         GoEmotions -> training/data/{split}.jsonl + stats.json
  baselines.py            B2: tf-idf + 28 logistic regressions, dev-tuned thresholds
  configs/train.yaml      hyperparameters for the W3/W4 transformer
eval/
  metrics.py              shared multilabel metrics (F1, ECE, threshold tuning)
  evaluate.py             B1 vs B2 comparison -> eval/reports/baselines.{md,json}
  golden_set.py           regression gate used by CI
docs/                     MODEL_CARD.md, DECISIONS.md
docker/                   Dockerfile, docker-compose.yml
```

---

## Baselines

Spec §3.4 wants the baselines reported, not just built. Measured on the official
GoEmotions test split (5,427 examples), thresholds tuned on dev only, everything
recomputed locally from the artifacts:

| baseline | macro-F1 | micro-F1 | ECE | p95 latency | size |
|---|---|---|---|---|---|
| B1 lexicon (VADER + cues) | 0.318 | 0.373 | 0.250 | 0.1 ms | 0.0 MB |
| B2 tf-idf + logreg | 0.449 | 0.523 | **0.054** | 3.4 ms | 12.4 MB |
| **B3 distilroberta (onnx)** | **0.526** | **0.591** | **0.006** | 10.4 ms warm | 311.1 MB |

Reproduce with `make eval B3=1`; the numbers, per-label table and interpretation
live in [`eval/reports/baselines.md`](eval/reports/baselines.md). Artifact parity and
latency: `make verify` → `eval/reports/artifact_check.json`.

Four findings the table alone would hide:

1. **B3 ranked better but was calibrated worse than B2** (raw ECE 0.113 vs 0.054),
and per-label isotonic regression fixed it: **0.006**, macro-F1 unchanged, thresholds
re-tuned. One global temperature barely helped (0.1133) — the miscalibration was per
label, which is the point. "Better F1 ⇒ better probabilities" was false, and the fix
was calibration rather than a nudge to the threshold.
2. **Tuned thresholds do most of the work for B3**: dev macro-F1 at a 0.5 cutoff was
0.404 after 3 epochs; with per-label thresholds on test it is 0.524. Comparing a
transformer at 0.5 against a tuned baseline is the standard way to overstate a win.
3. **int8 was rejected by the parity gate**: 0.162 max |Δprob| with top-1 agreement
still 1.00 — ranking intact, probabilities wrecked. The exporter shipped fp32 and
recorded `shipped_precision: fp32-fallback`. MatMul-only quantisation was measured
too and was *worse* (0.144, top-1 0.94, 190 MB), so the "exclude the embedding
Gather" theory is dead. fp32 at p95 **45.5 ms on 4 threads** meets the §2 target of
120 ms, so nothing is lost by shipping it.
4. **The 40-sentence golden set is a tripwire, not a benchmark**: B3 scored 92.5% there
against B1's 95% before calibration and now ties at 95.0%, while beating B1 by +0.206
macro-F1 on GoEmotions. The fixture was written alongside B1's cue list, so it cannot
rank scorers — which is why the gate skips cross-scorer comparisons instead of crying
regression.

## Accessibility (W5)

Verified in Chromium with `prefers-reduced-motion: reduce` and a keyboard-only walk:

| property | how it is satisfied |
|---|---|
| face motion | critically damped spring + blink timer both disable when reduced motion is set; the target pose is shown instead |
| arc autoplay | does **not** start under reduced motion (verified: button stays "Play", scrubber stays at 0); scrubber and sentence list still walk the arc by hand |
| keyboard path | skip link → nav → textarea → Explain → feedback; every control is reachable in order, `:focus-visible` outlines on all of them |
| emoji | never the only carrier: every glyph is paired with its emotion label and CLDR name in text |
| heatmap | per-token weight is spelled out in visually-hidden text ("weight plus 0.73"), not encoded by colour alone |
| charts | SVG has `role="img"` + a described label; the same data is reachable as timeline buttons |
| contrast | body text on panels ≥ 5.5:1; the warning panel uses a warm tint with dark text ≥ 4.6:1 |
| honest absence | where explanations cannot exist (container without torch) the button is replaced by an explanation of why, not an empty panel |

Not yet done: no automated axe-core run, and no screen-reader session with a real user. Both are listed as gaps rather than claimed.

## What is tested, and what is not

`make test` covers the parts that can be wrong in boring, expensive ways: the
mapping YAMLs (28 entries, single-glyph unicodes, no duplicate primaries, every
pick justified), archetype collapse, abstention and guardrail composition, the
HTTP contract including the SSE frame format, rate limiting, session scoping and
retention.

`eval/golden_set.py` is a tripwire, not a benchmark: 40 hand-written sentences,
currently 38/40 (95%) with B1. CI fails if that drops more than 2 points. The
number that matters for the report is macro-F1 on GoEmotions, and it does not
exist yet.

Not tested because not written: any transformer behaviour.

---

## Decisions worth knowing

Full list in [`docs/DECISIONS.md`](docs/DECISIONS.md). The four that shape
everything else:

1. **Abstention is a feature.** `max_prob < 0.35` → `state: "uncertain"`, a
   neutral tilted-head pose, and the UI says the text is ambiguous.
2. **Degradation is loud.** Missing artifacts mean the lexicon serves, `/health`
   says `degraded`, every response carries `degraded: true`, and `model_version`
   changes. Nothing pretends the fallback is the model.
3. **Mappings are data.** Both YAMLs are versioned, validated at boot, and
   unit-tested; their version string is stamped on every response.
4. **Crisis text is never stored and never scored.** The guardrail runs before
   inference, and guardrail results are not persisted.

---

## Roadmap (from `info.md` §12)

- **W1** ✅ repo, CI, FastAPI skeleton, `/health`, Docker, GoEmotions downloaded
- **W2** ✅ B1 + B2 with metrics, data pipeline, dev-tuned label thresholds
- **W3** ✅ two-head transformer trained (Colab T4, 26 min), calibrated, ONNX-exported
- **W4** int8 that passes parity (or fp16), AMP + dynamic padding to fix 85 ex/s
- **W5** ✅ accessibility pass: no autoplay under `prefers-reduced-motion`, verified keyboard path
- **W6** journal aggregate polish, weekly summary from real sessions
- **W7** feedback loop, bias probe across register/dialect
- **W8** eval report with B3, human study, model card numbers, demo video

## License

MIT.
