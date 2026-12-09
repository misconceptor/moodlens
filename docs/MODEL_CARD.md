# Model card — MoodLens

**Serving:** `distilroberta-base-goemotions-v1` (ONNX fp32) · **fallback:**
`vader-baseline-b1` · **reference baseline:** `b2-tfidf-lr-v1`
**Last updated:** 2026-12-02
**Owner:** single maintainer, portfolio project

> Estimated from text. Not a measurement of a person's feelings, not a diagnosis.

## What this system does

Given English text (1–2000 characters), it estimates:

1. a multi-label distribution over **27 GoEmotions emotions + neutral** (28 sigmoid outputs),
2. **valence** `[-1, 1]` and **arousal** `[0, 1]`,
3. a probability-weighted **face pose** (7 archetypes × 12 rig parameters),
4. an **emoji** plus two alternates,
5. token-level **evidence** for the top label.

It is a *rhetorical* tool: it says what the text sounds like, not what the author
feels.

## Intended use

- Exploring how a sentence reads to a model.
- A demo of multilabel emotion classification, calibration and abstention.
- Teaching material: the repository shows the baselines, the fallback path and
  the failures on purpose.

## Out of scope — do not use for

- Diagnosis, triage, or any mental-health assessment.
- Surveillance or scoring of third parties: employees, students, applicants,
  customers, partners.
- Any decision with consequences for a person.
- Non-English text (v1 is English-only; §12 lists multilingual as future work).

## Training data

- **GoEmotions** — 58k Reddit comments, 27 emotions + neutral, multi-label. Official
  train/dev/test split; used as-is (43,410 train / 5,426 dev / 5,427 test rows).
- **NRC-VAD** lexicon scores aggregated per example as weak supervision for the
  valence/arousal head — the `vad_source` field in the JSONL records which rows got it,
  and the weak labels are the reason VAD numbers are reported as agreement, not accuracy.

Known domain gap, stated in advance: Reddit comments are not a diary entry, a support
ticket or a chat with a friend. Register, length and dialect all differ. The model card
reports the gap rather than explaining it away — the bias probe (§8a of the report) measures
exactly this and finds register the fragile axis.

## B1: the runtime fallback

Serves when the transformer artifacts are absent; also the floor the project started
from. Deleting `training/artifacts/model.onnx` puts this back in charge, with
`degraded: true` on every response.

| Property | Value |
|---|---|
| Method | VADER compound score + hand-built per-label cue lexicon + linear scorer |
| Labels | 28 (27 + neutral), independent sigmoid decisions |
| Parameters | ~265 cue terms, 8 scalars — no training, nothing fitted |
| Latency | ~1 ms per request on one core |
| Size | ~0 on disk (ships in the image) |
| Calibration | none; probabilities are heuristic, not calibrated |
| Explanation | exact decomposition of the lexicon hits (not integrated gradients) |

### Measured behaviour

| Test | B1 lexicon | B2 tf-idf | B3 distilroberta |
|---|---|---|---|
| GoEmotions test macro-F1 (dev-tuned thresholds) | 0.318 | 0.449 | **0.524** |
| GoEmotions test micro-F1 | 0.373 | 0.523 | **0.589** |
| ECE (15 bins, mean over labels) | 0.250 | 0.054 | **0.006** |
| p95 latency per request | 0.1 ms | 3.4 ms | 10.4 ms warm / 45.5 ms at 4 threads / 13.1 ms in-container |
| artifact size | 0 MB (in image) | 12.4 MB | 311.1 MB |
| Golden set, 40 curated sentences, top-1 | **38/40 (95.0%)** | not run | **38/40 (95.0%)** — was 37/40 before isotonic calibration |

Full per-label table: [`eval/reports/baselines.md`](../eval/reports/baselines.md).

Three honest notes:

1. The earlier version of this card predicted "macro-F1 in the 0.25–0.35 range" for
   B1 before measuring anything. The measured value is **0.318** — the prediction
   held, which is worth saying out loud precisely because it usually does not.
2. The golden-set 95% is **not** a quality claim: 40 sentences written by the same
   person who wrote the cue lexicon. It guards the pipeline, nothing more.
3. ECE 0.250 vs 0.054 is the finding that matters for the product. The lexicon's
   scores *look* like probabilities and are not, which is why abstention exists and
   why no calibration claim is ever attached to the fallback path.

### B3: the serving model (distilroberta, two heads)

| property | value |
|---|---|
| method | `distilroberta-base` + mean-pooled 28-way emotion head + (valence, arousal) head |
| training | Colab T4, 3 epochs, batch 16, lr 2e-5, 26 min wall clock, 85 ex/s |
| data | GoEmotions official split, 43,410 train / 5,426 dev / 5,427 test |
| test macro-F1 | **0.524** (per-label thresholds tuned on dev) |
| test micro-F1 | 0.589 |
| ECE (test) | **0.006** per-label isotonic (raw 0.1225; T=0.90 → 0.1133) |
| Head B | valence Pearson r **0.778** vs the *weak* VAD targets (see caveat) |
| artifact | ONNX fp32, 311 MB, p95 45.5 ms per request at 4 threads |
| explanations | 32-step integrated gradients, ~2.4 s on CPU, on demand |

Three caveats that belong next to those numbers:

1. **Head B has no gold labels.** Valence/arousal were supervised on per-emotion VAD
   priors (NRC-VAD needs a licence we cannot automate), so r = 0.778 measures agreement
   with weak supervision, not with human valence ratings. SemEval-2018 EI-reg would be
   the honest benchmark and is not wired in yet.
2. **Calibration needed per-label work.** Raw ECE was 0.113 against B2's 0.054 despite a
   better macro-F1: the model ranked well and reported its confidence badly. One global
   temperature barely helped (0.1133); per-label isotonic regression took it to **0.006**
   with macro-F1 unchanged. The curves are fitted on dev and shipped in the artifact.
3. **Training had not converged.** Dev macro-F1 at a 0.5 cutoff rose 0.376 → 0.392 →
   0.404 across the three epochs — still climbing. More epochs (and AMP + dynamic
   padding, which would fix the 85 ex/s throughput) are the obvious next step, and are
   deliberately not applied retroactively so this artifact stays reproducible.

### Why int8 does not serve

The spec asks for a quantised graph. The export was produced, measured, and **rejected**:

| variant | max abs prob delta vs torch | top-1 agreement | size | verdict |
|---|---|---|---|---|
| fp32 | **0.000000** | 1.00 | 311 MB | **shipped** |
| int8, all ops | 0.1621 | 1.00 | 78 MB | rejected by parity gate |
| int8, MatMul only | 0.1439 | 0.94 | 190 MB | rejected, and worse on both axes |

Ranking survives quantisation; probabilities do not. Since the app's abstention state and
emoji suppression both read probabilities, shipping a 0.16-drift graph would have made
the uncertainty logic meaningless while looking like an optimisation. fp32 at 45.5 ms
p95 on 4 threads is inside the 120 ms target, so nothing is lost by waiting for a
quantisation recipe that passes.

## Abstention

If `max(prob) < 0.35`, the response is `state: "uncertain"`, the face goes to a
neutral tilted-head pose, and the UI says the text is ambiguous instead of guessing.

**It now fires — but only inside the data distribution.** Before calibration, no item
in a 400-row pool reached the threshold; after per-label isotonic calibration **6.5% of
GoEmotions test items** abstain and the neutral tilted-head pose appears for real
(verified in the UI). Out-of-domain input is still over-confident: `asdf qwer` →
`neutral` 0.96, `..........` → `neutral` 1.00. Isotonic only knows the in-domain
confidence distribution, so an explicit OOD signal remains future work. A confident
answer on nonsense is not evidence that the model understood it.

**Four OOD signals failed; the fifth ships.** Measured and rejected
(`eval/ood_probe.py`, `eval/ood_embedding_probe.py`, REPORT §8b–8c): unknown-token ratio
(byte-level BPE never emits `<unk>`), predictive entropy (gibberish is *less* entropic:
0.013 vs 0.088), Mahalanobis distance to a Ledoit–Wolf Gaussian (mean AUROC 0.63) and kNN
distance (0.29 — **below chance**). The distance signals invert because emotionless text
lands near `neutral`, the dominant class at the centre of the distribution: proximity
measures centrality, not typicality.

What works is an **in-domain language-model score**: a character 4-gram LM fitted on the
train split, mean per-character NLL, threshold calibrated on dev at a 2% false-alarm rate
(REPORT §8d). At that operating point it catches gibberish, Cyrillic and structured data
100%, code 86%, and **misses word salad entirely** (real English words in meaningless
order are perfectly predictable character by character — named as a limit, not hidden).
Shipped as `ood_lm.json` (0.5 MB), reported per response as
`ood: {flagged, score, threshold, signal}`, surfaced as a Studio banner. It flags the
**input's surface form** and never rewrites the prediction: `asdf qwer zxcv` still returns
`confident, neutral 0.959` *plus* `flagged: true`. Set `MOODLENS_OOD_GUARD=false` to
disable.

Two measured limits, stated rather than discovered by a user: **digits are the most
expensive characters** for the model (GoEmotions contains almost none), so a digit-heavy
sentence sits closest to the line — "The meeting is at 3pm in room 204." scores 3.25 against
a 3.358 threshold — and a short SQL fragment scored 2.49 and did not flag at all. Measured
false-alarm rate: 2% of GoEmotions rows by construction and 0/40 curated golden-set
sentences. The flag means *"unlike the training corpus"*, not *"meaningless"*.

An earlier build of this artifact stated a 2% false-alarm rate while producing 9%, because
its threshold was calibrated on the unpruned model and the pruned one shipped. The exporter
now measures through the served code path and a regression test pins the invariant
(REPORT §8d).

## Human evaluation (run — result negative)

The one question a test set cannot answer: does the rendered face read as the emotion the
text conveys? 9 raters × 30 fixed items, yes/no, plus a second annotator for κ
(`eval/reports/human_study_results.md`, REPORT §8).

| measure | value |
|---|---|
| endorsement ("yes, the face fits") | 0.681 |
| mean pairwise Cohen's κ across 9 raters | **0.138** (bar was 0.5) |
| κ, author-as-annotator vs the 9 raters | 0.219 |

**Because κ failed, the 0.681 is not a result about the face** — it cannot be separated from
how willing people were to say yes. What the study does establish is the *shape* of the
failure: 3 of 30 items were endorsed by all 9 raters and 3 by ≤ 3 of 9, concentrated in
`curiosity`, `approval` and `realization`. Rater notes point at the geometry, not the
classifier: brows read as a different emotion ("brows too low", "make brows ^ shaped"), eyes
too large for non-surprise emotions, and the mouth smiling on items that are clearly negative
("'assault' usually does not cause smiles").

Two deviations, disclosed rather than smoothed: n = 9 instead of the protocol's 10, and the
second annotator is the author, so that κ is a self-versus-audience number rather than an
independent reliability estimate.

**The notes were checked against the geometry, and the geometry held up.** Replaying the same
30 items through the serving path against FACS prototypes (`eval/face_readability.py`) shows
all 7 archetypes landing on their own prototypes, and the complaints decompose into: 2 items
where the *model's label* disagrees with the annotators (the face is faithful to a positive
label on a text people read as hostile), 2 where valence modulation flips the read emotion, and
4 soft-blend cases that are not defects. No item smiles on negative valence. A proposed
geometry fix measured at one item out of thirty and was reverted (D53). So the next step is a
fresh study pack — the 30 items here are contaminated — not a redesign of the face.

## Fairness and bias

- **A probe has been run** (`eval/bias_probe.py`, REPORT §8a / D44), with the important
  caveat that it is a hand-written variant set of **n = 10** per axis, not a sampled
  benchmark. Measured, on B3: **register** (formal ↔ casual) is the fragility axis —
  top-1 label survives only 70% of rewrites, mean |Δvalence| 0.70–0.74; **dialect
  spelling** barely moves either model (1.00 top-1 agreement); an author-marked
  **gender** clause changes 10% of answers. The expected result (dialect as the weak
  spot) did not reproduce, and the probe is published as measured rather than as
  expected.
- Known lexical bias risk remains and is *not* covered by that probe: African-American
  English and non-standard spellings are under-represented in VADER's lexicon and
  (very likely) in GoEmotions, so the baseline will systematically under-read affect in
  those registers. The probe varied spelling, not dialect grammar — a real dialect
  evaluation is still missing.
- Emoji picks were reviewed for cross-cultural ambiguity in the limited sense that
  every pick carries a written rationale and two alternates (§9 E3). That is
  review discipline, not a measured fairness result.

## Privacy

- No accounts; `session` is an anonymous UUID in a cookie.
- Text goes to the server and is stored for 30 days for `/history`, then deleted
  by a nightly job. `/history` does not echo text back unless the caller opts in.
- **Crisis text is never stored and never scored.**
- No third-party analytics, no external API calls at request time.

## Limitations

1. **Sarcasm and irony** are not detected and will not be in v1.
2. **Short text** ("ok", "fine") carries little signal; expect abstention.
3. **Multi-emotion text** is where the multilabel design helps, but the face can
   only blend, so "bittersweet" reads as a muted smile rather than two states.
4. **Arc mode** caps at 40 sentences; the cut is reported, not silent.
5. **Explanations** are not causal. On the transformer path they are integrated
   gradients against embeddings: evidence of influence, not proof.
6. **Domain gap** as described above.

## Ethical risks and mitigations

| Risk | Mitigation |
|---|---|
| Read as "detecting true feelings" | persistent disclaimer on every result view; abstention state; this card |
| Harm to a person in crisis | rule-based guardrail before inference, supportive panel, no emoji, no stored text |
| Emotion scoring of employees/students | explicitly a non-goal in the README and the plan |
| Silent degradation of the demo | `/health` + `degraded` flag + `model_version` on every response |
| Overclaiming accuracy | golden set labelled as a tripwire; GoEmotions numbers reported when measured |

## Contact

Portfolio project; issues in the repository. No support commitments.
