import { useEffect, useRef, useState } from "react";
import Face from "../components/Face";
import ValenceChart from "../components/ValenceChart";
import { useReducedMotion } from "../lib/spring";
import {
  NEUTRAL_FACE,
  streamArc,
  type ArcDone,
  type ArcSentence,
  type Support,
} from "../lib/api";

const DEMO =
  "I woke up hopeful. The morning was calm and quiet. Then the email arrived and my stomach dropped. " +
  "By the afternoon I was furious at everyone. Now I'm just tired and a little sad. Tomorrow I'll try again.";

const STEP_MS = 900;

export default function Arc() {
  const [text, setText] = useState(DEMO);
  const [sentences, setSentences] = useState<ArcSentence[]>([]);
  const [done, setDone] = useState<ArcDone | null>(null);
  const [support, setSupport] = useState<Support | null>(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  // Reduced motion: no autoplay, no timer. The scrubber and the sentence list still
  // walk the arc by hand, which is the accessible equivalent of the animation.
  const reducedMotion = useReducedMotion();

  const run = async () => {
    controller.current?.abort();
    const ticket = new AbortController();
    controller.current = ticket;

    setBusy(true);
    setSentences([]);
    setDone(null);
    setSupport(null);
    setIndex(0);
    setPlaying(false);
    setError(null);

    try {
      await streamArc(
        text,
        {
          onSentence: (sentence) => setSentences((previous) => [...previous, sentence]),
          onDone: (payload) => {
            setDone(payload);
            setPlaying(!reducedMotion && payload.sentences > 1);
          },
          onGuardrail: (payload) => setSupport(payload),
        },
        ticket.signal,
      );
    } catch {
      if (!ticket.signal.aborted) setError("The stream failed. Is the API running?");
    } finally {
      if (!ticket.signal.aborted) setBusy(false);
    }
  };

  useEffect(() => {
    if (!playing || reducedMotion || sentences.length === 0) return;
    const handle = window.setInterval(() => {
      setIndex((current) => Math.min(current + 1, sentences.length - 1));
    }, STEP_MS);
    return () => window.clearInterval(handle);
  }, [playing, reducedMotion, sentences.length]);

  useEffect(() => {
    if (playing && sentences.length > 0 && index >= sentences.length - 1) {
      setPlaying(false);
    }
  }, [playing, index, sentences.length]);

  const current = sentences[index] ?? null;
  const label = current?.emotions[0]?.label ?? "neutral";
  const valence = sentences.map((sentence) => sentence.vad.valence);

  return (
    <div className="arc">
      <section className="panel input-panel">
        <label className="field-label" htmlFor="paragraph">
          Paste a paragraph
        </label>
        <textarea
          id="paragraph"
          value={text}
          rows={6}
          maxLength={2000}
          onChange={(event) => setText(event.target.value)}
          spellCheck={false}
        />
        <div className="input-meta">
          <button type="button" className="button" onClick={run} disabled={busy || !text.trim()}>
            {busy ? "Splitting…" : "Play the arc"}
          </button>
          <span className="muted-text" aria-live="polite">
            {sentences.length > 0 ? `${sentences.length} sentences` : "one sentence at a time"}
          </span>
        </div>
      </section>

      {error && (
        <p className="banner banner--error" role="alert">
          {error}
        </p>
      )}

      {support && (
        <section className="panel support" role="alert">
          <h2>This text reads as a crisis</h2>
          <p>{support.message}</p>
          <ul className="support__resources">
            {support.resources.map((resource) => (
              <li key={resource.region}>
                <strong>{resource.region}:</strong> {resource.text}
              </li>
            ))}
          </ul>
        </section>
      )}

      {sentences.length > 0 && (
        <>
          <section className="panel face-panel" aria-label="Reaction over time">
            <Face face={current?.face ?? NEUTRAL_FACE} label={label} />
            <p className="muted-text">
              Sentence {index + 1} of {sentences.length} · {label} · valence{" "}
              {(current?.vad.valence ?? 0).toFixed(2)}
            </p>
            <div className="controls">
              <button
                type="button"
                className="button"
                onClick={() => setPlaying((value) => !value)}
                aria-pressed={playing}
              >
                {playing ? "Pause" : "Play"}
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(sentences.length - 1, 0)}
                value={index}
                aria-label="Scrub through sentences"
                onChange={(event) => {
                  setPlaying(false);
                  setIndex(Number(event.target.value));
                }}
              />
            </div>
          </section>

          <section className="panel" aria-labelledby="chart-heading">
            <h2 id="chart-heading">Emotional arc</h2>
            <ValenceChart
              values={valence}
              index={index}
              onSelect={(next) => {
                setPlaying(false);
                setIndex(next);
              }}
            />
          </section>

          <section className="panel" aria-labelledby="timeline-heading">
            <h2 id="timeline-heading">Sentences</h2>
            <ol className="timeline">
              {sentences.map((sentence, position) => (
                <li key={sentence.index}>
                  <button
                    type="button"
                    className={
                      position === index
                        ? "timeline__item timeline__item--active"
                        : "timeline__item"
                    }
                    onClick={() => {
                      setPlaying(false);
                      setIndex(position);
                    }}
                  >
                    <span className="timeline__chips" aria-hidden="true">
                      {sentence.emojis.slice(0, 2).map((pick) => (
                        <span key={pick.char}>{pick.char}</span>
                      ))}
                    </span>
                    <span className="timeline__text">{sentence.text}</span>
                    <span className="muted-text">{sentence.emotions[0]?.label}</span>
                  </button>
                </li>
              ))}
            </ol>
            {done?.truncated && (
              <p className="note note--warn">
                The paragraph was cut at {done.sentences} sentences. The rest was not
                analysed — visibly, not silently.
              </p>
            )}
            {done && (
              <p className="muted-text">
                {done.model_version} · {done.mapping_version} · {done.latency_ms.toFixed(0)} ms
              </p>
            )}
          </section>
        </>
      )}

      <p className="disclaimer">
        Estimated from text. Not a measurement of a person's feelings, not a diagnosis.
      </p>
    </div>
  );
}
