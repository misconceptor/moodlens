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
| B1 baseline (VADER → 28 labels) | **working**, also the runtime fallback |
| B2 (TF-IDF + logreg) | not yet — week 2 of the plan |
| B3 transformer (GoEmotions), ONNX export, temperature scaling | not yet — weeks 3–4 |
| Integrated gradients | implemented, needs the float torch checkpoint to run |
| Frontend (React/Vite) | not yet |
| Eval report, human study | not yet — week 8 |

Because the ONNX artifacts do not exist yet, the app currently serves **B1 and
says so everywhere**: `/health` returns `status: "degraded"`, `model_loaded:
false`, and every response carries `"degraded": true`. That is the fallback path
from spec §3.5 doing its job, not a bug.

---

## Quickstart

```bash
make install      # venv + runtime & dev dependencies
make run          # http://localhost:8000/docs
make test         # 110 tests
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
backend/tests/            110 tests: mapping data, guardrail, baseline, composition, HTTP, store
eval/golden_set.py        regression gate used by CI
training/                 artifacts contract + hyperparameters (no trainer yet)
docs/                     MODEL_CARD.md, DECISIONS.md
docker/                   Dockerfile, docker-compose.yml
```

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

- **W2** B2 baseline (TF-IDF + logreg), label thresholds, GoEmotions pipeline
- **W3** transformer Head A, dev macro-F1, temperature scaling
- **W4** Head B (valence/arousal aux), ONNX int8 export, latency measurement
- **W5** React frontend: `/studio` with the SVG face and live debounced analysis
- **W6** `/arc`, `/journal`, weekly aggregate
- **W7** explanation heatmap, accessibility pass, feedback loop
- **W8** eval report, human study, model card numbers

## License

MIT.
