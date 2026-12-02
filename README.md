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
| Calibrated abstention ("this text is ambiguous") | **working** |
| Crisis guardrail + supportive panel | **working** |
| SQLite store, session history, 30-day retention job, feedback | **working** |
| Token-attribution explanations | **working on the lexicon path** (exact decomposition) |
| B1 baseline (VADER → 28 labels) | **working**, also the runtime fallback — macro-F1 **0.318** on GoEmotions test |
| B2 (TF-IDF + logreg) | **working** — macro-F1 **0.449** (tuned) / micro-F1 0.523, ECE 0.054 |
| GoEmotions data pipeline | **working** — official splits, 43,410 / 5,426 / 5,427 |
| B3 transformer (GoEmotions), ONNX export, temperature scaling | not yet — weeks 3–4 |
| Integrated gradients | implemented, needs the float torch checkpoint to run |
| Frontend (React/Vite) | working: Studio, Arc, Journal, About |
| Eval report, human study | baselines done (`eval/reports/`); human study not yet — week 8 |

Because the ONNX artifacts do not exist yet, the app currently serves **B1 and
says so everywhere**: `/health` returns `status: "degraded"`, `model_loaded:
false`, and every response carries `"degraded": true`. That is the fallback path
from spec §3.5 doing its job, not a bug.

---

## Quickstart

```bash
make install      # venv + runtime & dev dependencies
make run          # http://localhost:8000/docs
make test         # 129 tests
```

Without `make`:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m uvicorn app.main:app --app-dir backend --port 8000
```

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
GoEmotions test split (5,427 examples), thresholds tuned on dev only:

| baseline | macro-F1 | micro-F1 | ECE | p95 latency | size |
|---|---|---|---|---|---|
| B1 lexicon (VADER + cues) | 0.318 | 0.373 | 0.250 | 0.1 ms | 0.0 MB |
| B2 tf-idf + logreg | **0.449** | **0.523** | **0.054** | 4.2 ms | 12.4 MB |

Reproduce with `make eval`; the numbers, per-label table and interpretation live
in [`eval/reports/baselines.md`](eval/reports/baselines.md).

Two findings worth keeping in mind when B3 lands:

1. **Tuned thresholds are doing real work for B1** (+0.157 macro-F1 over the 0.5
   cut). Any transformer must be compared against B2's *tuned* row, not its 0.5
   row, or the improvement will be overstated.
2. **B1's probabilities are not probabilities** (ECE 0.250 vs 0.054). That is the
   measured justification for the abstention state and for never claiming
   calibration on the fallback path.

---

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
- **W3** transformer Head A, dev macro-F1, temperature scaling
- **W4** Head B (valence/arousal aux), ONNX int8 export, latency measurement
- **W5** explanation heatmap on the real model, accessibility pass
- **W6** journal aggregate polish, weekly summary from real sessions
- **W7** feedback loop, bias probe across register/dialect
- **W8** eval report with B3, human study, model card numbers, demo video

## License

MIT.
