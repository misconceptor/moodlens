# Decisions

Dated, reversible, and written down so the next person (or future me) knows why
the code looks like this. Deviations from `info.md` are marked **[dev]**.

## Architecture

**D1. The repo root is the `moodlens/` folder.** `info.md` §10 shows a
`moodlens/` wrapper directory; the working copy is already named, so
`backend/`, `frontend/`, `training/` sit at the root. No functional difference.

**D2. One composition module, `app/analysis.py`.** The spec implies the API layer
would assemble results. Doing it in a framework-free module means the abstention
rule, the guardrail rule and the emoji ranking rule are unit-tested as plain
functions, and the API layer stays a serializer.

**D3. Boot order is strict: mappings → predictor → DB.** A malformed YAML raises
`MappingConfigError` and the process refuses to start. A missing model does not.
The distinction is deliberate: bad data is our bug, a missing artifact is an
expected deployment state.

**D4. The predictor is behind a `Protocol`.** Nothing above `ml/predictor.py`
imports `onnxruntime`, `transformers`, `torch` or `vaderSentiment`. Swapping to
xlm-roberta (§12) means adding a predictor class, not touching routes.

## Contract choices

**D5. [dev] `state` gains `"guardrail"`.** §6 defines `confident | uncertain` but
§9 requires crisis text to produce "no emoji, no face, a neutral supportive
panel". That needs a state the UI can branch on, so the enum is three-valued.

**D6. [dev] `support: {message, resources[]}` on guardrail responses only.** The
helpline text has to come from somewhere. It lives in
`backend/app/safety/crisis_phrases.yaml`, not in the frontend, so it can be
reviewed and translated without a JS deploy.

**D7. [dev] `face.blink_rate` rides inside `face`.** §5.1 derives blink rate from
arousal but §6 says `face: {rig params...}`. Sending it with the rig saves a
second field the client would always need.

**D8. [dev] `done` event carries `sentence_ids[]`.** Feedback (§S8) is per
prediction, and arc mode creates one prediction per sentence. Without the ids the
UI could not attach a verdict to the sentence the user is looking at.

**D9. `mode` is accepted on `/analyze` but does not change the analysis.**
`/analyze` always scores the whole input; the timeline lives in
`/analyze/stream`. Documented rather than silently ignored: the field is validated
and can later carry an aggregate-arc response without breaking clients.

**D10. Arc mode persists one row per sentence.** It is the only shape that lets
`/journal` show a partial mood arc later. Cost: a 40-sentence paragraph writes 40
rows. Acceptable for SQLite at this scale, and the retention job bounds it.

**D11. Crisis text is not persisted at all.** Not redacted, not stored-with-flag:
absent. A demo does not need that data, and a 30-day retention promise is weak
compared to simply not writing the row.

**D12. `thresholds.json` is reported, not applied.** Per-label thresholds decide
"did this label fire" for evaluation. The API returns calibrated probabilities and
suppresses *emoji* below `emoji_min_prob` (0.15), because zeroing probabilities
would make the emotion bars lie about what the model said. `model-info` exposes
the thresholds so nothing is hidden.

**D13. No `503 model down`.** §6 lists it, but a fallback predictor makes the
situation unreachable: ONNX problems surface at boot (→ degraded lexicon), not
mid-request. A request-time failure would be a bug worth a `500`, not a fake
outage. Documented so the omission is a choice, not an oversight.

**D14. Rate limiting is in-process, and SSE counts as one request.** My own
review of the plan flagged that 30 req/min collides with a 400 ms debounce: typing
a paragraph is ~10× the limit. The limit applies per *request* to `/analyze*` and
`/feedback`; `/analyze/stream` is one request no matter how many sentences it
emits. `Retry-After` is always set, and `/health`, `/model-info` and `/history`
are never limited — a monitor must always get an answer.

**D15. Timestamps are UTC, naive in the DB, ISO-8601 + `Z` on the wire.** SQLite
has no timezone type; storing aware datetimes silently loses the offset and makes
the retention comparison dialect-dependent.

## ML and mapping

**D16. The baseline is hand-tuned, not fitted — and says so.** `POS_BASE`,
`POLARITY_SLOPE` and the cue weights in `lexicon_fallback.py` were chosen so that
plain text lands on neutral above the abstention line and a polarity word plus two
cues lands above 0.85. That is engineering, not learning. It has one job: be a
floor and a fallback. Its GoEmotions macro-F1 will be reported honestly when
`eval/` runs it against the test split.

**D17. Ambiguous cue words were removed, not tuned.** `right` ("right now") and
`works` ("it works") were approval cues until they beat `joy` on "what a great
day…". Deleting an ambiguous cue is a correctness fix; reweighting it to win one
example would be overfitting to the fixture.

**D18. The bundled mini-lexicon exists for boot, not for accuracy.**
`vaderSentiment` is a hard dependency of B1, but if the wheel is missing the app
must still start (§3.5 spirit). ~70 words, negation-aware, clearly labelled
`lexicon_source: "bundled"` in `/health`.

**D19. Explanation on the fallback path is a decomposition, not attribution.**
It reports exactly which lexicon hit produced the top label's probability. It is
*not* integrated gradients and is not described as such anywhere in the UI copy
or the API.

**D20. [dev] Integrated gradients need the float torch checkpoint.** int8 ONNX
graphs have no usable gradients. `explainer.available()` returns False when
`training/artifacts/torch/` is absent, and `/model-info` reports
`explanation_available: false`. The alternative — approximating IG with finite
differences on the quantized graph — would produce numbers that look like
attributions and are not.

**D21. Emoji suppression threshold (0.15) is lower than the abstention threshold
(0.35).** Abstention is about the *face* and the message; the emoji rule only
prevents a 0.02 emotion from getting a glyph. Both are settings, both are reported
by `/model-info`.

**D22. Emoji rationale lives on the primary entry only.** The rationale justifies
*the pick*; attaching copies to both alternates tripled the review surface for no
information.

**D23. `emotions_to_face.yaml` holds archetype parameters only.** The modulation
coefficients (0.35 valence, 0.30/0.20 arousal) are behaviour of the renderer and
live in `mapping/face.py`, where they are unit-tested against the rig contract.

**D27. Archetype collapse is `max`, not `sum` (found by looking at the rendered
face).** The first implementation summed the 28 label probabilities per
archetype and normalised. Because the 28 outputs are independent sigmoids that
all sit around 0.2–0.45 on ordinary text, eleven mediocre negative labels
outweighed one confident `neutral`… and the face *smiled* at "the email arrived
and my stomach dropped", while the bars above it said `neutral`. The face is the
headline feature; a rig that contradicts the numbers is worse than no rig. An
archetype is now as present as its strongest label, which matches multi-label
semantics ("joy is on the face because something in the joy family fired") and is
guarded by two tests, one of which is explicitly a regression test for the smile
at bad news.

## Testing and evaluation

**D24. The golden set is a tripwire, not a benchmark.** 40 hand-written
sentences with an `accept` list, currently 38/40 with B1. It is labelled as a
pipeline-regression check in both the README and the script's docstring, because a
curated 40-example accuracy is exactly the number that gets misquoted as model
quality.

**D25. Tests use stubs for the composition rules.** Asserting that "an
unconfident model produces `state: uncertain`" should not depend on the lexicon's
numbers. `StubPredictor` supplies the probabilities; the lexicon gets its own
separate sanity tests for direction and shape.

**D26. One guardrail test asserts a known false positive.** "our documentary is
about suicide prevention" fires. Keeping it as a green test makes the limitation
visible in CI instead of being discovered by a user; the mitigation is the tone of
the panel, not a smarter matcher.

## Data pipeline and baselines (W2)

**D28. The GoEmotions TSVs are downloaded directly, not through `datasets`.**
`data/{train,dev,test}.tsv` *are* the official split, weigh 7 MB, and keep pyarrow
out of the image. `--source hf` exists for the Hub route. The label order is read
from the download's own `emotions.txt` and mapped **by name** onto `EMOTIONS`; a
silent order mismatch would quietly corrupt every number downstream, so a mismatch
is a hard exit.

**D29. The parser detects the layout instead of assuming one.**
`data/*.tsv` turned out to be **pre-aggregated** (`text \t label_ids \t comment_id`)
— majority voting already applied upstream — while the raw annotated dump is
per-rater (`text \t id \t rater \t rater \t rater`). The two are distinguished by
whether the second column is digit/commas, and `--min-agreement` is documented as
applying only to the per-rater layout. This was found by the parser failing loudly
on `'eebbqej'`, not by reading documentation.

**D30. One metrics module, and thresholds are tuned on dev only.**
B1 and B2 are measured by `eval/metrics.py` — same matrices, same F1 definition,
same ECE binning, same threshold grid. Tuning on test would have added roughly
+0.15 macro-F1 to B1's headline for free; that is the kind of free that makes a
report worthless.

**D31. B2 is reported but does not serve.** It beats B1 by +0.131 macro-F1, but
spec §3.5 makes the lexicon the degradation floor, and a second tokenisation path
plus a 12 MB pickle buys nothing that the W3 transformer will not replace. The
report says this explicitly so "we built it and did not ship it" is a decision, not
an omission.

**D32. VAD supervision falls back to per-emotion priors.** NRC-VAD needs a licence
acceptance that cannot be automated, so `prepare_data.py` takes `--vad-lexicon`
and otherwise averages a hand-written (valence, arousal) point per emotion. The
JSONL records `vad_source` per example so no later head-B metric can be reported
without knowing which supervision produced it.

## Training run (W3)

**D33. The training path is frozen once an artifact exists.** The first real run
(Colab T4, 3 epochs, 26 min) produced 85 ex/s. Two known inefficiencies remain:
static `padding="max_length"`, and fp32 without AMP — together roughly 2–3× of
wasted compute. They are left in place on purpose: the artifact was produced by this
code, and improving the trainer afterwards would make `train_report.json`
unreproducible from the shipped source. Fixes land as W4 optimisations, with the
next run's report saying which flags were used.

**D34. `--device` must be explicit in every training script, and logged.** The
calibration step silently ran on CPU on the first Colab run (model loaded, never
moved) — invisible until a 30-minute hang. Every script now resolves the device
explicitly and prints it in its first line, and `train_report.json` records it, so a
slow run can never be mistaken for a fast one.

## First real model (W3 results)

**D35. Explanations are on demand, because 32-step IG costs 1.9 s.** Measured on the
serving path: 14–18 ms per request with `explain=false`, 1.87–1.94 s with IG. Running
that on every debounced keystroke would make the Studio page feel broken while
producing attributions nobody asked for. The API keeps the spec's method unchanged
(32 steps, zero baseline); the UI just stops requesting it until the user presses
"Explain this". Cutting IG_STEPS to make the number look better was the alternative
and would have quietly changed what §3.7 specifies.

**D36. int8 was rejected by our own parity gate, and the obvious fix made it worse.**
int8 (all ops): 0.162 max |Δprob|, top-1 1.00, 78 MB. MatMul-only + per-channel:
0.144, top-1 **0.94**, 190 MB — worse on both axes, killing the "quantise the
embedding Gather" theory. Since abstention and emoji suppression both read
probabilities, a 0.16-drift graph would have made the uncertainty logic decorative.
fp32 ships: 311 MB, p95 45.5 ms at 4 threads, well inside the 120 ms target. The gate
is the only reason this is a paragraph instead of a silent degradation.

**D37. The golden set was scorer-bound, so the gate now refuses cross-scorer
comparisons.** Before calibration B3 scored 92.5% on the 40 curated sentences against
B1's 95%, while beating B1 by +0.206 macro-F1 on GoEmotions — the sentences were written
around B1's cue list. After isotonic calibration (D45) B3 reaches **95.0%, tying B1**,
which weakens the "favours B1" claim but does not change the rule: a fixture recorded
against one scorer cannot judge another, because the recorded baseline is only meaningful
for the scorer that produced it. The gate used to compare any run against a recorded baseline and
called B3 a regression. It now compares only when the scorer matches the recorded one
and otherwise reports both numbers and skips. A gate that fails for a category error
teaches people to ignore the gate.

**D38. Better ranking does not mean better probabilities, and the card says so.**
(Fixed by D45 — isotonic calibration — but the finding stands and is kept as written.)
B3 macro-F1 0.524 vs B2's 0.449, but ECE 0.113 vs 0.054. Temperature scaling barely
helped (0.1225 → 0.1133 at T=0.90), so the miscalibration is not a single global
squeeze; per-label isotonic regression is the next thing to try. Until then the
transformer's probabilities are described as good enough to rank with, not to bet on —
which is also why the abstention threshold stayed at 0.35 rather than being retuned to
make the demo feel better.

## W4: two measured outcomes

**D39. Dynamic padding is worth 1.86×, and it ships off by default.** Measured on the
same CPU smoke run (bert-tiny, 800 examples): 263 ex/s with static `max_length` padding,
**488 ex/s** with per-batch padding, identical dev metrics (0.0760 vs 0.0757 macro-F1 —
the maths is unchanged, only padding tokens disappear). `--amp` (fp16 autocast + grad
scaler) is wired for CUDA behind its own flag, unmeasured because there is no GPU here.
Both default to **off** so the shipped artifact stays reproducible from the code that
produced it (D33): a future run opts in and its `train_report.json` records
`amp`/`dynamic_padding`, which is what makes the two runs comparable at all.

**D40. Dynamic int8 is not salvageable for this model; static QDQ is the open path.**
Five recipes were measured against the torch checkpoint on the real graph
(`training/quant_experiment.py`, results in `eval/reports/w4_quant_experiment.json`):

| recipe | max abs prob delta | top-1 | size |
|---|---|---|---|
| all ops | 0.1621 | 1.00 | 78 MB |
| exclude head Gemm | 0.1621 | 1.00 | 78 MB |
| exclude embedding Gather | 0.1169 | 0.94 | 190 MB |
| exclude both | 0.1169 | 0.94 | 190 MB |
| MatMul-only, per-channel | 0.1439 | 0.94 | 190 MB |

None comes near the 0.01 tolerance, and the "exclude the embedding Gather" theory is
dead: it improves the probability delta while *losing* top-1 agreement and doubling the
file. The conclusion is not "tune the flags" but "dynamic quantisation is the wrong
tool here" — static QDQ with a calibration set (`quantize_static` + a reader over dev
texts) is the remaining option, and it is deferred rather than half-done. fp32 at
45.5 ms p95 on 4 threads already meets the latency target, so deferring costs nothing
except image size.

**D41. Smoke runs write to a scratch directory, because they silently destroyed the
shipped checkpoint.** Measuring D39 with `--backbone prajjwal1/bert-tiny` overwrote
`training/artifacts/torch/two_head.pt` (328 MB distilroberta → 17 MB bert-tiny): the
trainer always wrote to the shipping path. Predictions stayed correct (they come from
`model.onnx`), but integrated gradients would have run on the wrong weights — a
corruption that produces plausible-looking output and no error. Restored from the
release zip and re-verified (`fp32 parity 0.0000`, top-1 1.00). Every training script
now takes `--artifacts-dir`, `make smoke` targets `/tmp/moodlens-smoke`, and the check
is an md5 of `two_head.pt` before and after a smoke run.

**D42. The image is 1.42 GB, and the first build was 2.96 GB for one reason.** A
`chown -R /app` *after* `COPY training/artifacts` rewrote all 400 MB into a new layer
(`+740 MB`); moving the `useradd/chown` before the copy and using `COPY --chown=` fixed
it. The rejected int8 candidate and the fp32 hardlink are excluded via `.dockerignore` —
only `model.onnx` serves. Container numbers: **cold start 3 s**, `/health` → `ok`,
`precision: fp32-fallback`, DB writes to the `/data` volume, guardrail intact, and
`explanation_available: false` because torch is not installed in the image (reported by
`/model-info`, not hidden).

## W5–W8 outcomes

**D46. The cheap OOD signals were tested and rejected, so OOD stays unsolved.** With
abstention working in-domain, the obvious next step looked cheap. Both candidates failed
on measurement: byte-level BPE emits **no `<unk>` token at all** (0.000 ratio even for
Cyrillic input, so the textbook signal does not exist for this tokenizer), and predictive
entropy points the wrong way — gibberish has *lower* entropy (0.013) than real sentences
(0.088), because the failure is confident nonsense. Shipping either would have flagged
ordinary text as out-of-domain while passing `asdf qwer` as normal. The honest state is
"not solved"; a real detector needs embedding distance or a language-model score. Also
learned here: isotonic curves can emit exactly 0.0 and 1.0, which broke entropy math
(`log(0)`), so both the serving path and the evaluator now clip to [0.001, 0.999].

**D43. The abstention state was decorative before calibration, and the report said
so.** (Revived by D45: 6.5% of test items now abstain.) Building the human-study pack could not find a single item under the 0.35
threshold in a 400-row pool, and probing out-of-domain input showed why: `asdf qwer` →
`neutral` **0.97**, `..........` → `neutral` 0.99, `hmm` → `neutral` 0.71. B1 is no
better (`ok` → 0.57). The state is implemented and unit-tested, and the UI branch is
real — but no real input reaches it. Fixing this by moving the threshold would
manufacture abstentions without repairing confidence, so the honest responses are
per-label isotonic calibration (the ECE 0.113 problem — done in D45, which brought
abstention back) and an explicit out-of-domain signal (unknown-token ratio or
predictive entropy), which is still future work: gibberish remains confidently
neutral even after calibration.

**D45. Per-label isotonic calibration ships, and it supersedes temperature rather than
composing with it.** The report's two ugliest findings were the same finding: raw B3 had
ECE 0.1225 (worse than B2's 0.054) and its abstention state never fired, because it
answered gibberish with 0.97 confidence. A single temperature barely moved ECE (0.1133).
Per-label isotonic regression, fitted on dev and shipped as `artifacts/isotonic.json`,
gives:

| mapping | ECE (test) | abstention rate | min top prob | macro-F1 |
|---|---|---|---|---|
| raw | 0.1225 | 0.0% | 0.628 | 0.524 |
| temperature 0.90 | 0.1133 | 0.0% | 0.641 | 0.523 |
| **isotonic** | **0.0076** | **6.5%** | **0.141** | **0.526** |

Three things this decision records because they were not obvious:

1. **The corrections are alternatives, not stages.** The curves are fitted on raw
   probabilities; composing temperature first fed them different inputs and *doubled*
   gibberish confidence while cutting the abstention rate from 6.5% to 3.7%. The serving
   path now applies one or the other, never both, and `/health` reports which.
2. **Calibration changed the argmax on 28% of test items** (1,544 / 5,427) because
   isotonic is only monotone *per label*. Macro-F1 did not drop (0.524 → 0.526, thresholds
   re-tuned on calibrated dev), but a reordering this large is a fact worth stating rather
   than discovering later in a diff of predictions.
3. **It does not fix out-of-domain input.** `asdf qwer` is still `neutral` 0.96: isotonic
   knows the in-domain confidence distribution and nothing else. An explicit OOD signal
   remains the open item — and the report says so instead of implying calibration solved
   everything.

**D44. The bias probe inverted the expected result, so it was published as measured.**
Register (formal/casual) is the fragility axis — B3 keeps its top-1 label on only 70% of
register rewrites, with mean |Δvalence| 0.70–0.74 — while dialect spelling and a
gender-marking clause barely move either model. That is the opposite of the usual worry
and it is reported with n = 10 and a hand-written variant set as loud caveats. Writing
the probe *before* looking at the output is what made this publishable; a probe tuned
afterwards would have found whatever was wanted.

**D47. The SPA is served by FastAPI, not by nginx.** `docker compose up` used to be
half an app: the container answered `/api/v1/*` and the UI only existed behind the Vite
dev server, so §12's "serves all four pages" was true of the repo and false of the
image. The fix is a Node build stage whose `dist/` is copied into the Python image and
mounted with `StaticFiles(html=True)` at "/", registered *after* the routers so nothing
shadows `/api`. Hash routing means there is no server-side deep-link problem to solve.
Cost: a second build stage (node:20-slim, not shipped) and 173 kB of assets — the image
stayed 1.42 GB because the runtime layers did not change. The alternative, nginx as a
second container, buys nothing here: it would add a process, a config file and an
`/api` proxy rule to do what one `mount` call already does.

**D48. The human-study analysis was written and tested before any responses existed.**
The protocol promises the analysis cannot be tuned to flatter the result, and that promise
is only credible if the code predates the data — so `eval/human_study_analysis.py` and its
13 tests were committed with no responses in existence. What is checked now is the
arithmetic, not the study: κ is validated against hand-computed cases *and* against
`sklearn.metrics.cohen_kappa_score` on random data, so a bug in my own implementation
would be caught rather than published as the project's only human-facing number. Two
behaviours were decided in advance rather than after seeing data: a blank cell is a skip,
not a "no" (a skipped item is not a negative answer); and when both raters are constant,
chance agreement is 1 and κ is 0/0 — scored as 1.0 for unanimous agreement with a printed
footnote, because silently returning 0.0 would call perfect agreement a failure. The script
prints "nothing to analyse yet" on an empty run: no data must never render as a zero.

**D49. OOD detection: the pre-registered gate failed for both distance arms, and the
inversion is the finding.** My own §8b text recommended embedding distance as the real fix,
so I tested it instead of leaving the recommendation standing on faith. Two arms were
fixed *in advance* — Mahalanobis to one Ledoit–Wolf Gaussian, and kNN to the 10 nearest dev
embeddings because the 28-cluster emotion space makes a single Gaussian the wrong shape —
with one gate for both (AUROC ≥ 0.90 on ≥ 3 families and ≤ 2% in-domain false alarms).
Result: 0/5 families pass for either arm; mean AUROC 0.63 and 0.29. kNN being **below
chance** is the informative part: kNN and entropy fail in the same direction because
emotionless input maps near `neutral`, the dominant class at the centre of the cloud,
while real GoEmotions sentences sit out toward the extremes. Proximity therefore ranks
empty text as more typical than real text. The general lesson, which I did not expect when
running §8b: **distance-to-training-distribution is not an anomaly signal for a model whose
output space is dominated by one class** — it measures centrality, and centrality is not
typicality. Named next steps (LM perplexity under an in-domain model; an explicit unknown
class trained on augmented OOD) and nothing shipped: a gate that fires on 4% of genuine
nonsense while flagging real sentences is worse than honest over-confidence, because it
looks like a fix. The two arms and the failed gate are in the report so the next person
does not spend a day rediscovering this.

**D50. The OOD guard ships, because the fifth signal actually passed the gate the first
four failed — and because it reports rather than rewrites.** §8b and §8c rejected four
signals; §8c named LM scoring as the fix. I tested the cheap version (character 4-gram LM
on train rows, threshold on dev) against the *same* pre-registered gate: 4/5 families at
AUROC ≥ 0.99, gibberish and Cyrillic caught 100% at a 2% false-alarm rate, word salad
caught 0% (real words are perfectly predictable character by character — that limit is
named in the response's own documentation rather than hidden). Shipping decision, made
before seeing the numbers and held to after: the flag is **additive**. It adds
`ood: {flagged, score, threshold, signal}` to the response and a banner in the Studio; it
does not touch `state`, the probabilities, the emoji or the face. The temptation was to
map OOD → `uncertain`, which would have been tidier and would have made the two rules
indistinguishable in the logs — and would have let a broken detector silently rewrite
predictions. `asdf qwer zxcv` now says `confident, neutral 0.959, flagged: true`: both
facts, side by side, for the reader to weigh. Default is on because 0/30 curated
GoEmotions-style items fire and only 2% of in-domain rows do by construction;
`MOODLENS_OOD_GUARD=false` exists for anyone who prefers the old silence. `/health`
reports `available: false` when the artifact is missing, because a guard that vanishes
without a trace is worse than no guard.

**D51. The first shipped threshold was calibrated on a different model than the one that
served, and only measuring the shipped path caught it.** `export_ood_lm.py` pruned the
tables for size (contexts with support ≥ 20, top-12 continuations) *after* computing the
threshold on the unpruned language model. Pruning raises scores, so the stored 2.724
produced a **9%** false-alarm rate against a documented 2%: 2 of the 40 golden-set
sentences flagged, including "The meeting is at 3pm in room 204." The family AUROCs, the
response schema, the tests and the live banner all looked correct — ranking was untouched,
only the cut was in the wrong place, which is the failure mode that survives unit tests
because nothing asserts the *calibration* invariant. Fix, structural rather than numeric:
the exporter instantiates the same `OutOfDomainDetector` the API serves with, and every
number it writes (threshold, FPR, family AUROCs) is computed through that object. Then a
regression test asserts the artifact's stated false-alarm rate against its own scoring path
— the assertion that would have failed by 7 points. Corrected artifact: threshold **3.358**,
dev FPR 2.0%, **0/40** golden-set flags, and the digit sentence now sits just under the
line at 3.25. Recorded rather than quietly re-exported because the interesting part is the
class of bug: any "compression step after calibration" can silently rewrite the operating
point, and the only defence is to calibrate through the code that serves.

**D52. The human study ran, failed its κ bar, and is published with that verdict attached.**
9 raters × 30 items gave 0.681 endorsement and mean pairwise κ 0.138 (min −0.343) against a
0.5 bar, so the endorsement figure is not a measurement of the face — it cannot be separated
from rater yea-saying, and the analysis script (written before the data existed, D48) refuses
to call it reliable rather than quietly reporting "68% of raters agreed". Three deviations
are stated in the report instead of smoothed: n = 9 instead of 10; the second annotator is
the author, so κ(annotator, raters) = 0.219 is a self-versus-audience number and not
independent reliability; and the pack contained no `uncertain` items, so the abstention face
got no test. What made the study worth running anyway is the per-item spread and the notes:
3/30 items satisfied all nine raters and 3/30 satisfied ≤ 3, concentrated in curiosity,
approval and realization, and six sheets independently complained about the same three
geometry features (brows too low / not ^-shaped, eyes too large, mouth smiling on negative
text). That converts a vague "does the face work?" into a specific mapping change with a
testable target — and the follow-up must use a *fresh* pack, since ten people have now seen
these 30 items. The temptation was to report 0.681 as "the face reads correctly 68% of the
time"; κ exists precisely to stop that sentence, and the fact that the number looked fine is
what makes the discipline worth keeping.

**D53. The face turned out to be the wrong thing to fix, and the measurement of an
implemented fix is what settled it.** D52 concluded from the study's notes that the next
iteration was a geometry change. Before redesigning on six free-text notes I replayed the same
30 items through the serving path against FACS prototypes (`eval/face_readability.py`), and it
took the opposite position: all 7 archetypes already land on their own prototypes, the smile
bug from D27 is genuinely gone (0 items smile on negative valence), and the notes' three
complaints decompose into two annotation mismatches (items 19, 21 — the model reads a negative
text as positive and the face faithfully draws it), two modulation flips (6, 20), and four
soft-blend cases that are not defects at all. I had already written the fix my hypothesis
implied — a quadrant fallback that lends emotion geometry when `neutral` dominates — and it
measured at **+0.02 mean expressiveness and one item out of thirty**, with prototype coherence
unchanged. Reverted. Two lessons recorded rather than learned privately: free-text criticism
is not a diagnosis until it is decomposed into countable failure types, and a fix needs its
before/after on the same fixtures before it earns a line of code. What actually remains is a
model whose valence is ≈ 0 on affectless text — a neutral face there is correct — and a
handful of label disagreements that belong to the benchmark, not the rig. So the next step is a
fresh study pack to see whether κ = 0.138 even reproduces, not a speculative face redesign.

**D54. Round 1 never tested abstention because its pack was built from the wrong model, and
round 2 fixes the generator rather than the claim.** The report said the pack "could not find
any items under the 0.35 threshold" and concluded that the abstention face was untested because
GoEmotions contains no ambiguous items. Rebuilding the search exposed both halves as wrong:
`human_study_pack.py` scored candidates through ONNX + temperature calibration, while the API
serves isotonic — on a 300-row sample the temperature path's minimum top-1 is 0.729 (nothing can
fall under 0.35) and the serving path puts 6.7% of rows there, minimum 0.221. That is the second
instance of one bug class in this project: **measuring a parallel implementation instead of the
artifact that serves**, after D51's OOD threshold. Round 2's generator therefore searches through
`PredictorRegistry`, finds four abstentions immediately, and puts them in the pack — so the next
study tests the pose that was previously only claimed. Two further design changes came from round
1 rather than from theory: no text is reused (normalised comparison against the 30 burnt items),
and the pack is *deliberately* 21/9 split between items the automated proxy calls coherent and
items it suspects, because that split is the experiment — if proxy-suspect items draw more human
disagreement, the cheap deterministic check can replace another human round; if they do not, the
proxy remains only a regression gate. Either way the result must be reported per stratum, never
pooled, or the deliberate mix becomes a fabricated average.

**D55. Round 2 replicated the disagreement and killed the proxy's bid to replace humans.**
5 raters × 30 fresh items gave endorsement 0.873 and κ 0.127 — against round 1's 0.681 and
0.138. The κ landed in the same place on different texts with different people while endorsement
moved 19 points, which settles the question round 1 left open: the disagreement is a property of
the face-raters pairing, not of those particular 30 items, and endorsement without κ measures
politeness. The expensive part of the round was the point of it: the pack was deliberately 21/9
between items the FACS proxy calls coherent and items it suspects, so the proxy could be tested
as a cheap substitute for a human round. It failed, and in the wrong direction for the project —
the suspect items were endorsed *more* consistently (0.911, zero splits) than the coherent ones
(0.857, five splits). So the automated check stays what D53 said it was, a regression gate for
geometry, and the report now says in two independent rounds that it cannot predict human
disagreement. The abstention pose, untested in round 1 because of a measurement bug (D54),
finally has data: four items at 0.60/1.00/0.60/0.40, including a fully endorsed non-committal
face for an insult with an ambiguous target — not proof of quality, but proof of "not broken".
Two costs are recorded rather than hidden: n = 5 with no second annotator means the protocol's κ
is not computable this round, and the pack's deliberate stratum mix means the pooled 0.873 must
never be quoted alone.

**D56. The retrain produced the same model, and the only reason that was visible is that the
training report records its own flags.** A second Colab run was launched to spend four more
epochs on the transformer (dev macro-F1 was still climbing: 0.376 → 0.392 → 0.404) with
`--dynamic-padding --amp`. What came back had a **bit-identical checkpoint** (`two_head.pt` md5
`78af307a…`) and a `train_report.json` reading `epochs: 3, amp: false, dynamic_padding: false`:
the uploaded notebook predated the change, so cell 6 ran the old command and the run was a
faithful *reproduction* rather than a retrain. Two things made this catchable instead of
invisible — the report records the resolved config, including the two flags, and the checkpoint
hash is compared rather than assumed. The remedy is structural: the notebook is generated from
`colab/build_notebook.py` and now carries the flags in cell 6, so "run the notebook" and "run the
retrain" are the same action; and the header says so. The re-exported artifacts were still worth
keeping: `make verify` re-ran the parity gate (fp32 |Δprob| 1e-6, int8 0.1621 — over tolerance,
so fp32 ships as before) and `eval/evaluate.py` reproduced the shipped numbers exactly (macro-F1
0.526, micro 0.591, ECE 0.006), which is the first independent confirmation that the published
figures come out of the artifact and not out of one lucky run. Also fixed here: `make bundle`
was zipping `study/`, i.e. two rounds of volunteers' answers, into the archive meant for Colab;
it is excluded now, and the upload is 356 kB instead of 5.9 MB.
