import { useEffect, useRef, useState } from "react";
import EmojiRow from "../components/EmojiRow";
import EmotionBars from "../components/EmotionBars";
import Face from "../components/Face";
import Heatmap from "../components/Heatmap";
import {
  ApiError,
  NEUTRAL_FACE,
  analyze,
  fetchModelInfo,
  sendFeedback,
  type Analysis,
  type ExplanationToken,
} from "../lib/api";

const DEBOUNCE_MS = 400;
const MAX_CHARS = 2000;

const DEMO = "I love this so much, it's amazing!";

export default function Studio() {
  const [text, setText] = useState(DEMO);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [explanation, setExplanation] = useState<ExplanationToken[] | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<"correct" | "wrong" | null>(null);
  const [thinking, setThinking] = useState(false);
  const [explainAvailable, setExplainAvailable] = useState<boolean | null>(null);
  const [labels, setLabels] = useState<string[]>([]);
  const [correction, setCorrection] = useState<string | null>(null);
  const requestId = useRef(0);

  useEffect(() => {
    // Explanations need the float torch checkpoint; the container image ships
    // without torch, so offering the button there would produce an empty panel.
    fetchModelInfo()
      .then((info) => {
        setExplainAvailable(Boolean(info.explanation.explanation_available));
        setLabels(info.labels);
      })
      .catch(() => setExplainAvailable(null));
  }, []);

  useEffect(() => {
    const trimmed = text.trim();
    if (!trimmed) {
      setAnalysis(null);
      return;
    }

    const ticket = ++requestId.current;
    const handle = window.setTimeout(async () => {
      setThinking(true);
      try {
        // explain=false on purpose: 32-step integrated gradients costs ~1.9 s on CPU
        // against ~15 ms without it. The "why" view is fetched on demand below.
        const result = await analyze(trimmed, false);
        if (ticket !== requestId.current) return; // a newer keystroke won
        setAnalysis(result);
        setExplanation(null);
        setError(null);
        setFeedback(null);
      } catch (caught) {
        if (ticket !== requestId.current) return;
        setError(
          caught instanceof ApiError
            ? caught.status === 429
              ? "Slow down a moment — the rate limit is 30 analyses per minute."
              : caught.message
            : "Could not reach the API.",
        );
      } finally {
        if (ticket === requestId.current) setThinking(false);
      }
    }, DEBOUNCE_MS);

    return () => window.clearTimeout(handle);
  }, [text]);

  const explain = async () => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setExplaining(true);
    try {
      const result = await analyze(trimmed, true);
      setExplanation(result.explanation);
    } catch {
      setError("Could not compute the explanation.");
    } finally {
      setExplaining(false);
    }
  };

  const guardrail = analysis?.state === "guardrail" ? analysis.support : null;
  const uncertain = analysis?.state === "uncertain";
  const topEmotion = analysis?.emotions[0]?.label ?? "neutral";

  const note = (verdict: "correct" | "wrong") => {
    if (!analysis) return;
    setFeedback(verdict);
    setCorrection(null);
    void sendFeedback(analysis.prediction_id, verdict).catch(() => setFeedback(null));
  };

  const correct = (label: string) => {
    if (!analysis) return;
    setCorrection(label);
    void sendFeedback(analysis.prediction_id, "wrong", label).catch(() =>
      setCorrection(null),
    );
  };

  return (
    <div className="studio">
      {analysis?.degraded && (
        <p className="banner banner--warn" role="status">
          Running the lexicon fallback ({analysis.model_version}) — the transformer
          artifacts are not installed, so these numbers are a floor, not the model.
        </p>
      )}
      {error && (
        <p className="banner banner--error" role="alert">
          {error}
        </p>
      )}
      {analysis?.ood?.flagged && (
        <p className="banner banner--warn" role="status">
          <strong>This text does not look like the text this model was trained on.</strong>{" "}
          It reads {analysis.ood.score.toFixed(2)} against a familiarity threshold of{" "}
          {analysis.ood.threshold.toFixed(2)} (a character n-gram language model fitted on
          the training corpus, which is short social text). Nonsense, code, other
          languages, structured data and text full of numbers or times trip this. The
          emotions below are still what the model computed — they are simply unlikely to
          mean anything.
        </p>
      )}

      <section className="panel input-panel">
        <label className="field-label" htmlFor="text">
          Paste text
        </label>
        <textarea
          id="text"
          value={text}
          maxLength={MAX_CHARS}
          rows={7}
          onChange={(event) => setText(event.target.value)}
          placeholder="A sentence, a review, a chat log, a diary entry…"
          spellCheck={false}
        />
        <div className="input-meta">
          <span className="muted-text">
            {text.length}/{MAX_CHARS} characters
          </span>
          <span className="muted-text" aria-live="polite">
            {thinking
              ? "analysing…"
              : !analysis
                ? "waiting for text"
                : analysis.state === "guardrail"
                  ? "crisis support shown"
                  : `read as ${topEmotion}`}
          </span>
        </div>
        {analysis &&
          (explanation === null && explainAvailable !== false ? (
            <div className="why-cta">
              <button
                type="button"
                className="button"
                onClick={explain}
                disabled={explaining}
              >
                {explaining ? "computing…" : "Explain this"}
              </button>
              <span className="muted-text">
                32-step integrated gradients over input embeddings — about 2 s on CPU,
                so it is not recomputed on every keystroke.
              </span>
            </div>
          ) : explanation !== null ? (
            <Heatmap tokens={explanation} method="integrated-gradients" />
          ) : (
            <p className="muted-text">
              Explanations need the float torch checkpoint, which this deployment does
              not ship. Predictions are unaffected.
            </p>
          ))}
      </section>

      {guardrail ? (
        <section className="panel support" role="alert" aria-labelledby="support-heading">
          <h2 id="support-heading">This text reads as a crisis</h2>
          <p>{guardrail.message}</p>
          <ul className="support__resources">
            {guardrail.resources.map((resource) => (
              <li key={resource.region}>
                <strong>{resource.region}:</strong> {resource.text}
              </li>
            ))}
          </ul>
          <p className="muted-text">
            No emoji, no face, and this text was not stored.
          </p>
        </section>
      ) : (
        <>
          <section className="panel face-panel" aria-label="Reaction">
            <Face face={analysis?.face ?? NEUTRAL_FACE} label={topEmotion} muted={uncertain} />
            {analysis && (
              <dl className="vad">
                <div>
                  <dt>valence</dt>
                  <dd>{analysis.vad.valence.toFixed(2)}</dd>
                </div>
                <div>
                  <dt>arousal</dt>
                  <dd>{analysis.vad.arousal.toFixed(2)}</dd>
                </div>
              </dl>
            )}
            {uncertain && (
              <p className="note note--warn">
                Uncertain: the top emotion is below the confidence threshold, so the
                face is holding a neutral, tilted pose.
              </p>
            )}
          </section>

          {analysis && <EmojiRow emojis={analysis.emojis} />}
          {analysis && <EmotionBars emotions={analysis.emotions} uncertain={!!uncertain} />}
        </>
      )}

      {analysis && analysis.state !== "guardrail" && (
        <section className="panel feedback" aria-labelledby="feedback-heading">
          <h2 id="feedback-heading">Did it read the text right?</h2>
          <div className="feedback__buttons">
            <button
              type="button"
              className={feedback === "correct" ? "chip chip--active" : "chip"}
              onClick={() => note("correct")}
              aria-pressed={feedback === "correct"}
            >
              Thumbs up
            </button>
            <button
              type="button"
              className={feedback === "wrong" ? "chip chip--active" : "chip"}
              onClick={() => note("wrong")}
              aria-pressed={feedback === "wrong"}
            >
              Thumbs down
            </button>
          </div>

          {feedback === "wrong" && labels.length > 0 && (
            <div className="feedback__correction">
              <label className="field-label" htmlFor="correction">
                Which was it?
              </label>
              <select
                id="correction"
                value={correction ?? ""}
                onChange={(event) => {
                  if (event.target.value) correct(event.target.value);
                }}
              >
                <option value="">pick the right label (optional)</option>
                {labels.map((label) => (
                  <option key={label} value={label}>
                    {label}
                  </option>
                ))}
              </select>
              <span className="muted-text" aria-live="polite">
                {correction ? `recorded: ${correction}` : ""}
              </span>
            </div>
          )}
          <p className="muted-text">
            Feedback is stored against this prediction id for a future active-learning
            pool. It does not retrain anything yet.
          </p>
          <p className="muted-text">
            {analysis.model_version} · {analysis.mapping_version} ·{" "}
            {analysis.latency_ms.toFixed(1)} ms
          </p>
        </section>
      )}

      <p className="disclaimer">
        Estimated from text. Not a measurement of a person's feelings, not a diagnosis.
      </p>
    </div>
  );
}
