import type { EmotionScore } from "../lib/api";

interface Props {
  emotions: EmotionScore[];
  uncertain: boolean;
}

export default function EmotionBars({ emotions, uncertain }: Props) {
  return (
    <section className="panel" aria-labelledby="emotions-heading">
      <h2 id="emotions-heading">Emotions</h2>

      {uncertain && (
        <p className="note note--warn">
          The text is ambiguous. The model would be guessing, so it is saying so
          instead.
        </p>
      )}

      {emotions.length === 0 ? (
        <p className="muted-text">No emotion estimate for this text.</p>
      ) : (
        <ul className="bars">
          {emotions.map(({ label, prob }) => {
            const percent = Math.round(prob * 100);
            return (
              <li key={label} className="bar">
                <span className="bar__label">{label}</span>
                <span className="bar__track" aria-hidden="true">
                  <span className="bar__fill" style={{ width: `${percent}%` }} />
                </span>
                <span className="bar__value">{percent}%</span>
                <span className="visually-hidden">
                  {label}: {percent} percent confidence
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
