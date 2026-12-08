import { useEffect, useState } from "react";
import { fetchModelInfo, type ModelInfo } from "../lib/api";

export default function About() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModelInfo()
      .then(setInfo)
      .catch(() => setError("Could not load the model card."));
  }, []);

  if (error) {
    return (
      <div className="about">
        <p className="banner banner--error" role="alert">
          {error}
        </p>
      </div>
    );
  }

  if (!info) {
    return (
      <div className="about">
        <p className="muted-text">Loading the model card…</p>
      </div>
    );
  }

  const explanationAvailable = Boolean(info.explanation.explanation_available);

  return (
    <div className="about">
      <section className="panel">
        <h2>What this is</h2>
        <p>
          MoodLens estimates the emotions a piece of English text reads as. It returns a
          ranked list with confidences, an emoji, and an animated face driven by seven
          face archetypes blended by probability and modulated by valence and arousal.
        </p>
        <p className="note">{info.card.disclaimer}</p>
      </section>

      <section className="panel">
        <h2>Model status</h2>
        <dl className="facts">
          <div>
            <dt>model</dt>
            <dd>{info.model_version}</dd>
          </div>
          <div>
            <dt>mappings</dt>
            <dd>{info.mapping_version}</dd>
          </div>
          <div>
            <dt>degraded</dt>
            <dd>{info.degraded ? `yes (${info.fallback_reason})` : "no"}</dd>
          </div>
          <div>
            <dt>explanations</dt>
            <dd>
              {explanationAvailable
                ? "integrated gradients (float checkpoint present)"
                : "lexicon decomposition only — no float checkpoint installed"}
            </dd>
          </div>
          <div>
            <dt>calibration</dt>
            <dd>
              {String(info.predictor.calibration ?? "unknown") === "isotonic"
                ? "per-label isotonic (fitted on dev, curves shipped with the model)"
                : "single temperature — per-label curves not shipped"}
            </dd>
          </div>
          <div>
            <dt>text limit</dt>
            <dd>{info.limits.max_text_chars} characters</dd>
          </div>
          <div>
            <dt>arc limit</dt>
            <dd>{info.limits.arc_max_sentences} sentences</dd>
          </div>
          <div>
            <dt>abstains below</dt>
            <dd>{info.limits.uncertain_threshold} top probability</dd>
          </div>
          <div>
            <dt>retention</dt>
            <dd>{info.retention_days} days</dd>
          </div>
        </dl>
        {info.degraded && (
          <p className="banner banner--warn" role="status">
            The transformer artifacts are not installed, so a lexicon baseline is
            answering. Every response is marked <code>degraded: true</code> and the face
            is driven by that baseline, which is honest but blunt.
          </p>
        )}
      </section>

      <section className="panel">
        <h2>Limitations</h2>
        <p>{info.card.limitations}</p>
        <ul className="bullets">
          <li>Sarcasm and irony are not detected; they will not be in v1.</li>
          <li>Short texts carry little signal — expect the uncertain state.</li>
          <li>
            The face can only blend, so "bittersweet" reads as a muted smile rather than
            two states at once.
          </li>
          <li>Explanations are evidence of influence, not proof of cause.</li>
          <li>Not for diagnosis, and not for scoring other people.</li>
        </ul>
      </section>

      <section className="panel">
        <h2>Labels and archetypes</h2>
        <p className="muted-text">
          {info.labels.length} model outputs collapse onto {info.archetypes.length} face
          archetypes:
        </p>
        <ul className="label-grid">
          {info.labels.map((label) => (
            <li key={label}>
              <strong>{label}</strong>
              <span className="muted-text"> → {info.emotion_to_archetype[label]}</span>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel">
        <h2>Emoji mapping</h2>
        <p className="muted-text">
          Data, not code: versioned in git, reviewed, and unit-tested. Each pick carries
          its rationale, and two alternates are always offered.
        </p>
        <table className="mapping">
          <thead>
            <tr>
              <th scope="col">emotion</th>
              <th scope="col">emoji</th>
              <th scope="col">rationale</th>
            </tr>
          </thead>
          <tbody>
            {info.labels.map((label) => {
              const entries = info.emojis[label] ?? [];
              return (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  <td className="mapping__emoji">
                    <span aria-hidden="true">
                      {entries.map((entry) => entry.char).join(" ")}
                    </span>
                    <span className="visually-hidden">
                      {entries.map((entry) => entry.name).join(", ")}
                    </span>
                  </td>
                  <td>{entries[0]?.rationale ?? ""}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      <section className="panel">
        <h2>Privacy</h2>
        <ul className="bullets">
          <li>No accounts. Your session is an anonymous id in a cookie.</li>
          <li>Text is stored for /history, then deleted by a nightly retention job.</li>
          <li>Crisis text is never stored and never scored.</li>
          <li>No third-party analytics, and no request leaves this server.</li>
        </ul>
      </section>

      <p className="disclaimer">{info.card.disclaimer}</p>
    </div>
  );
}
