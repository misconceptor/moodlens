================================================================================
MOODLENS — TEXT EMOTION → EMOJI + ANIMATED FACE
Web application project plan (Python + ML)
Status: complete v1 scope. Everything below is committed; open choices are
listed only under "Future work".
================================================================================

0. WHAT THE APP IS
--------------------------------------------------------------------------------
A web app: user pastes text (a sentence, a review, a chat log, a diary entry).
The app shows:
  1. The emotions detected, as a ranked list with calibrated confidences.
  2. The top matching emoji, plus 2 runner-ups.
  3. An animated face that reacts to the text — continuously, not by swapping
     between static pictures.
  4. A "why" view: which words drove the result.
  5. A timeline mode: long text is split into sentences and the face plays the
     emotional arc over time.

One-line pitch: "Paste text, watch a face feel it."

Why this scope is finished: the user can arrive, paste text, get a meaningful
answer, see why, correct it, see their history, and read honest limitations —
without any dependency on future work.


1. PRODUCT SCOPE
--------------------------------------------------------------------------------
IN SCOPE (v1, must all ship)
  S1  Analyze a single text (up to 2000 chars) and get emotions + emoji + face.
  S2  Live analysis while typing (debounced, 400 ms).
  S3  Top-3 emotion bars with confidence, plus an explicit low-confidence state.
  S4  Animated face driven by emotion vector + valence/arousal.
  S5  Emoji output: top-1 highlight + 2 alternates, from a versioned config.
  S6  Explanation: token heatmap from integrated gradients.
  S7  Arc mode: paragraph → sentence-by-sentence timeline with scrubbing.
  S8  Feedback: user marks a prediction right/wrong and can pick the right label.
  S9  Journal: local history of analyses + weekly aggregate mood summary.
  S10 Model card, limitations, and crisis-text guardrail.

LANGUAGE
  v1 is English-only. Russian/multilingual is explicitly OUT (see section 12);
  the model call is behind an interface so the swap is a backend change only.

OUT OF SCOPE (v1)
  User accounts, auth, multi-tenant storage, speech input, GIF retrieval,
  TTS, on-device browser inference, real-time collaboration, mobile app.

NON-GOALS (never)
  Diagnosis, mental-health assessment, surveillance of third parties,
  emotion scoring of employees or students.


2. ARCHITECTURE
--------------------------------------------------------------------------------
  Browser (React + Vite + TypeScript)
     |
     |  HTTPS / JSON + SSE
     v
  FastAPI (Python 3.11, uvicorn)
     |-- api/       routes, schemas, validation
     |-- ml/        tokenizer, model, lexicon fallback, calibration, explainer
     |-- mapping/   emotion -> face params, emotion -> emoji (YAML, versioned)
     |-- store/     SQLite: predictions, feedback (SQLAlchemy)
     v
  ONNX Runtime (int8 quantized transformer, baked into the image)

  Single process, single container. No task queue, no Redis, no GPU at runtime.
  Inference target: p95 <= 120 ms per 128-token request on 4 vCPU.


3. ML DESIGN
--------------------------------------------------------------------------------
3.1 Labels
  28 outputs = 27 GoEmotions emotions + neutral.
  Multi-label, not multi-class: sigmoid per label, BCE loss. "Bittersweet" is
  real data and a softmax forces a lie.

3.2 Model (one model, two heads)
  Backbone : distilroberta-base (English, fast, ~82M params)
  Head A   : linear -> 28 logits (multi-label emotion)
  Head B   : linear -> 2 values, tanh-scaled to valence [-1,1], arousal [0,1]
  Auxiliary targets for Head B: NRC-VAD lexicon scores aggregated per example
  (weak supervision). This is what makes continuous face motion possible.

3.3 Training recipe (reproducible)
  Data      : GoEmotions (58k Reddit comments), official train/dev/test split.
  Eval extra: SemEval-2018 Task 1 EI-reg (valence/arousal) for Head B sanity.
  Params    : lr 2e-5, AdamW, 3 epochs, batch 16, max_len 128, seed 42,
              linear warmup 10%, weight decay 0.01.
  Loss      : BCEWithLogitsLoss, pos_weight from inverse label frequency;
              Head B: SmoothL1 * 0.3 added to total loss.
  Selection : best dev macro-F1 (Head A) + dev Pearson r (Head B).
  Post-hoc  : per-label decision thresholds tuned on dev by maximising F1;
              temperature scaling for calibration (report ECE before/after).
  Export    : ONNX, dynamic int8 quantization via onnxruntime.quantization.
  Artifacts : model.onnx, thresholds.json, calibration.json, card.json.

3.4 Baselines that must be reported (this is the value of the ML section)
  B1  VADER lexicon only, thresholded to the 28 labels.
  B2  TF-IDF + logistic regression (scikit-learn).
  B3  Fine-tuned transformer (above).
  Table in the report: macro-F1, micro-F1, ECE, p95 latency, model size, CPU/GPU.

3.5 Runtime fallback
  If ONNX model or its artifacts are missing at boot, the app serves B1 (lexicon)
  and sets "degraded": true in every response and a banner in the UI. The demo
  never dies on a missing file.

3.6 Confidence and abstention
  If max emotion probability < 0.35, return state "uncertain": the face goes to a
  neutral tilted-head pose and the UI says "the text is ambiguous" instead of
  guessing. Reporting abstention honestly is a feature, not a shortfall.

3.7 Explanation
  Integrated gradients over input embeddings (captum), 32 steps, zero baseline.
  Sum attributions to token level, return normalised signed weights.
  Top 8 tokens only, so the payload stays small.


4. EMOTION -> EMOJI MAPPING
--------------------------------------------------------------------------------
  A YAML file, versioned in git, one entry per label:
    label, primary emoji, two alternates, one-line rationale.
  Ranking rule: sort by probability, but suppress emoji for labels below
  threshold; never return more than 3; always include at least one.
  The file is data, not code — it is unit-tested (28 entries, valid unicodes,
  no duplicates) and reviewed like any other source file.


5. EMOTION -> FACE MAPPING
--------------------------------------------------------------------------------
5.1 Approach
  Seven face archetypes: joy, sadness, anger, fear, surprise, disgust, neutral.
  Each archetype is a complete parameter set. The final face is the probability-
  weighted blend of archetypes (the 27 labels are collapsed onto these 7 in the
  same config), then modulated by valence and arousal:
    mouth_corner  += 0.35 * valence
    eye_open      += 0.30 * (arousal - 0.5)
    blink_rate     = 2 + 6 * (1 - arousal)       blinks per 10 s
    brow_raise    += 0.20 * arousal
  Parameters are clamped to [-1,1] and smoothed client-side (critically damped
  spring, ~150 ms) so the face never snaps.

5.2 The 12 rig parameters (SVG paths, no 3D, no external assets)
  brow_inner_raise, brow_outer_raise, brow_angle,
  eye_open, eye_squint, pupil_scale,
  mouth_corner, mouth_open, mouth_width, lip_press,
  cheek_raise, head_tilt
  Plus idle animation: blink, micro-tilt drift, breathing scale.

5.3 Why SVG and not three.js
  Deterministic, ~40 KB, renders identically in headless screenshots for the
  report, and is trivially testable: the same parameter object always yields the
  same markup. Getting the mapping right matters more than the renderer.


6. API CONTRACT
--------------------------------------------------------------------------------
POST /api/v1/analyze
  req : { text: str[1..2000], mode: "single" | "arc", explain: bool = true }
  res : {
    prediction_id, model_version, mapping_version, degraded: bool,
    language: "en",
    state: "confident" | "uncertain",
    emotions: [{label, prob}] (sorted, top 5),
    vad: {valence, arousal},
    emojis: [{char, name, score}] (1..3),
    face: {rig params...},
    explanation: [{token, weight}] | [],
    latency_ms
  }

POST /api/v1/analyze/stream     SSE; one event per sentence in arc mode:
  event: sentence -> {index, text, emotions, vad, face, emojis}
  event: done     -> {prediction_id, latency_ms}

POST /api/v1/feedback
  req : { prediction_id, verdict: "correct" | "wrong", corrected_label?: str }
  res : { accepted: true }            stored for the active-learning pool

GET  /api/v1/model-info   model version, labels, thresholds, card text
GET  /api/v1/history      last 50 analyses for the browser session id
GET  /api/v1/health       {status, model_loaded, degraded, uptime_s}
POST /api/v1/guardrail     internal: crisis-phrase check on raw text

Errors: 422 validation, 429 rate limit (30 req/min per session), 503 model down.
Every response carries model_version and mapping_version — non-negotiable for
reproducibility.


7. FRONTEND
--------------------------------------------------------------------------------
  /studio    Textarea left, face + emoji + bars right. Live debounced analysis.
             Token heatmap under the textarea. Feedback thumbs per result.
  /arc       Paragraph in, sentence timeline out: valence curve chart, face
             synced to a scrubber, play/pause, per-sentence emoji chips.
  /journal   History list from the session, weekly aggregate mood strip, export
             JSON. Raw text is not shown again unless the user opts in.
  /about     Model card, label list, mapping table, limitations, disclaimer.

  Accessibility: re reduced-motion disables face motion and shows the target
  pose; keyboard-only path through all controls; contrast-checked palette;
  every emoji has a text label next to it (emoji alone is not accessible).


8. DATA AND STORAGE
--------------------------------------------------------------------------------
  SQLite file (volume-mounted in dev, named volume in prod).
  tables:
    predictions(id, ts, text_hash, text, emotions_json, vad_json, face_json,
                emoji_json, model_version, mapping_version, latency_ms, session)
    feedback(id, prediction_id, verdict, corrected_label, ts)
  No accounts. session = UUID in localStorage. /history is scoped to it.
  Retention: 30 days, nightly cleanup job; /about states this plainly.


9. SAFETY AND ETHICS
--------------------------------------------------------------------------------
  E1  Crisis phrases (self-harm, suicide intent) short-circuit the pipeline:
      no emoji, no face, a neutral supportive panel with a local helpline line.
      Rule-based list in config + unit test with positive and negative examples.
  E2  Persistent disclaimer on every result view: "Estimated from text. Not a
      measurement of a person's feelings, not a diagnosis."
  E3  Emoji mapping reviewed for cross-cultural ambiguity; the YAML stores the
      rationale for each pick, and alternates are always shown.
  E4  Bias probe in the evaluation report: same sentiment, varied register,
      dialect, and author-marked gender; report the F1 spread.
  E5  No third-party analytics, no text leaving the server, /about says so.


10. REPOSITORY LAYOUT
--------------------------------------------------------------------------------
  moodlens/
    backend/
      app/main.py                 FastAPI app factory
      app/api/analyze.py  arc.py  feedback.py  meta.py
      app/ml/predictor.py         load + infer + calibrate
      app/ml/lexicon_fallback.py  VADER baseline used at runtime too
      app/ml/explainer.py         integrated gradients
      app/mapping/emotions_to_face.yaml
      app/mapping/emotions_to_emoji.yaml
      app/mapping/labels.py       collapse 27 -> 7 archetypes
      app/store/models.py  repo.py
      app/safety/guardrail.py
      tests/                      unit + api + golden set
    training/
      prepare_data.py  train.py  calibrate.py  export_onnx.py  evaluate.py
      configs/train.yaml
      artifacts/                  model.onnx, thresholds.json, calibration.json
    frontend/
      src/pages/{Studio,Arc,Journal,About}.tsx
      src/components/{Face,EmojiRow,EmotionBars,Heatmap,ValenceChart}.tsx
      src/lib/api.ts  src/lib/spring.ts
    eval/   report generation, human-study sheets
    docs/   MODEL_CARD.md  DECISIONS.md  README.md
    docker/Dockerfile  docker-compose.yml
    pyproject.toml  Makefile  .github/workflows/ci.yml


11. EVALUATION PLAN
--------------------------------------------------------------------------------
  Model
    - macro-F1 and micro-F1 on GoEmotions test, per-label precision/recall.
    - Confusion matrix on argmax (communication aid for the report).
    - ECE before/after temperature scaling; reliability diagram.
    - Head B: Pearson r and MAE vs SemEval EI-reg gold.
    - Ablations: VADER only / TF-IDF / transformer / transformer+VAD aux.
  System
    - p50, p95, p99 latency on 128- and 512-token inputs; throughput req/s.
    - Memory footprint, cold-start time, image size.
  Human study (the part most projects skip)
    - 10 volunteers x 30 fixed outputs: "does this face express the emotion the
      text conveys?" yes/no; compute agreement and Cohen's kappa vs a second
      annotator. Target: kappa >= 0.5. Report the real number either way.
  Golden-set regression
    - 200 held-out examples with expected top-1 labels; CI fails if macro-F1
      drops more than 2 points below the recorded baseline.


12. MILESTONES (8 weeks)
--------------------------------------------------------------------------------
  W1  Repo, CI, FastAPI skeleton, /health, Docker runs. GoEmotions downloaded.
  W2  Baselines B1 + B2 with metrics. Data pipeline and label thresholds.
  W3  Transformer trained (Head A), dev macro-F1 measured; calibration.
  W4  Head B (VAD aux) + ONNX export + latency measurement + fallback path.
  W5  Face rig + mapping YAMLs + studio page with live analysis.
  W6  Arc mode with SSE + valence chart + journal + history.
  W7  Explanation heatmap, guardrail, feedback loop, accessibility pass.
  W8  Evaluation report, human study, model card, README, demo video, slides.

  Definition of done: `docker compose up` on a clean machine serves all four
  pages, the eval report has every number in section 11, CI is green, and the
  README reproduces the model from raw data with one command.


13. FUTURE WORK (deliberately not v1)
--------------------------------------------------------------------------------
  Russian and multilingual (xlm-roberta swap), speech-to-emotion, TTS prosody
  driven by arousal, GIF retrieval by emotion embedding, on-device
  transformers.js inference, active-learning retraining loop from feedback,
  user accounts with an explicit consent flow.


14. RISKS AND MITIGATIONS
--------------------------------------------------------------------------------
  Reddit-domain training data is not your users' text  -> show uncertainty,
    collect feedback, report the domain gap in the model card.
  Sarcasm is systematically mismeasured                 -> accept it, label the
    failure mode in the report instead of pretending otherwise.
  Arc mode latency on long paragraphs                   -> SSE per sentence,
    cap at 40 sentences, truncate visibly.
  Face looks uncanny or dead                            -> idle animation plus
    a motion reduce toggle; validate with the human study, not by taste.
  Slipping from "estimated emotion" to "detected truth" -> the disclaimer and
    the uncertain state exist precisely to prevent that framing.