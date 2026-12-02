# Model card — MoodLens

**Version:** `vader-baseline-b1` (serving today) / `distilroberta-goemotions-v1`
(trained, not yet shipped)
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

## Training data (planned, not yet used)

- **GoEmotions** — 58k Reddit comments, 27 emotions + neutral, multi-label.
  Official train/dev/test split.
- **NRC-VAD** lexicon scores aggregated per example as weak supervision for the
  valence/arousal head.
- **SemEval-2018 Task 1 EI-reg** for external sanity-checking of valence/arousal.

Known domain gap, stated in advance: Reddit comments are not a diary entry, a
support ticket or a chat with a friend. Register, length and dialect all differ.
The model card will report the gap rather than explain it away.

## Current model: B1 lexicon baseline

What actually serves requests today.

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

| Test | Result |
|---|---|
| Golden set, 40 curated sentences, top-1 with `accept` list | 38/40 (**95.0%**) |
| GoEmotions test split macro-F1 | **not measured yet** |
| ECE | not applicable (not calibrated in any meaningful sense) |

The 95% is **not** a quality claim. The fixture is 40 sentences written by the
same person who wrote the cue lexicon; it exists to catch pipeline regressions,
and it is labelled that way in `README.md`, `eval/golden_set.py` and D24 of
`docs/DECISIONS.md`. The honest expectation for B1 on GoEmotions is macro-F1 in
the 0.25–0.35 range, which is why a transformer is the point of the project.

### Observed failure modes (from the golden set and manual probing)

| Input | Result | Why |
|---|---|---|
| "wait, what? I don't understand what you mean at all" | `neutral` | negation kills the VADER signal; "understand" is not a cue |
| "I feel awful about letting them down." | `disapproval` | "awful" is a disapproval cue; "letting … down" is not modelled |
| Sarcasm ("great, another Monday") | positive labels | systematically mismeasured; accepted as a limitation |
| Text with no cue words but strong sentiment | collapses to `neutral` | the scorer needs lexical evidence |

## Abstention

If `max(prob) < 0.35`, the response is `state: "uncertain"`, the face goes to a
neutral tilted-head pose, and the UI says the text is ambiguous instead of
guessing. Reporting abstention is a feature (§3.6), not a shortfall.

## Fairness and bias

- No bias evaluation has been run yet. §11 requires a probe: same sentiment with
  varied register, dialect and author-marked gender, reporting the F1 spread.
  Until that exists, this section is a promise, not a result.
- Known lexical bias risk: African-American English and non-standard spellings are
  under-represented in VADER's lexicon and (very likely) in GoEmotions, so the
  baseline will systematically under-read affect in those registers.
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
