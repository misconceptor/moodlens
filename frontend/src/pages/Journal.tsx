import { useEffect, useMemo, useState } from "react";
import {
  fetchFeedbackSummary,
  fetchHistory,
  type FeedbackSummary,
  type HistoryItem,
} from "../lib/api";

interface DaySummary {
  day: string;
  label: string;
  count: number;
  valence: number | null;
}

function summariseWeek(items: HistoryItem[]): DaySummary[] {
  const days: DaySummary[] = [];
  const now = new Date();

  for (let offset = 6; offset >= 0; offset -= 1) {
    const date = new Date(now);
    date.setUTCDate(now.getUTCDate() - offset);
    const key = date.toISOString().slice(0, 10);
    const today = items.filter((item) => item.ts.slice(0, 10) === key);
    const valence = today.length
      ? today.reduce((sum, item) => sum + item.vad.valence, 0) / today.length
      : null;
    days.push({
      day: key,
      label: date.toLocaleDateString(undefined, { weekday: "short" }),
      count: today.length,
      valence: valence === null ? null : Math.round(valence * 100) / 100,
    });
  }
  return days;
}

export default function Journal() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [feedback, setFeedback] = useState<FeedbackSummary | null>(null);
  const [includeText, setIncludeText] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    fetchHistory(includeText)
      .then((history) => {
        if (!cancelled) {
          setItems(history);
          setError(null);
        }
      })
      .catch(() => {
        if (!cancelled) setError("Could not load the history.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    fetchFeedbackSummary()
      .then((summary) => {
        if (!cancelled) setFeedback(summary);
      })
      .catch(() => {
        /* the summary is additive: history still renders without it */
      });
    return () => {
      cancelled = true;
    };
  }, [includeText]);

  const week = useMemo(() => summariseWeek(items), [items]);

  const weekSummary = useMemo(() => {
    const cutoff = new Date();
    cutoff.setUTCDate(cutoff.getUTCDate() - 7);
    const recent = items.filter((item) => new Date(item.ts) >= cutoff);
    if (recent.length === 0) return null;

    const meanValence =
      recent.reduce((sum, item) => sum + item.vad.valence, 0) / recent.length;
    const counts = new Map<string, number>();
    for (const item of recent) {
      const label = item.emotions[0]?.label ?? item.state;
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }
    const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
    const uncertain = recent.filter((item) => item.state === "uncertain").length;

    return {
      count: recent.length,
      meanValence,
      topLabel: top[0],
      topCount: top[1],
      uncertain,
    };
  }, [items]);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(items, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "moodlens-history.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="journal">
      <section className="panel">
        <h2>This week</h2>

        {weekSummary ? (
          <p className="week-summary">
            <strong>{weekSummary.count}</strong> analyses · mean valence{" "}
            <strong>{weekSummary.meanValence >= 0 ? "+" : ""}{weekSummary.meanValence.toFixed(2)}</strong>{" "}
            · most common{" "}
            <strong>{weekSummary.topLabel}</strong> ({weekSummary.topCount}×)
            {weekSummary.uncertain > 0 && (
              <span className="muted-text">
                {" "}
                · {weekSummary.uncertain} abstained as ambiguous
              </span>
            )}
          </p>
        ) : (
          <p className="muted-text">
            No analyses in the last seven days, so there is nothing to average. An empty
            aggregate is not a neutral mood.
          </p>
        )}

        <ul className="week">
          {week.map((day) => {
            const height = day.valence === null ? 4 : Math.max(4, Math.abs(day.valence) * 100);
            const positive = (day.valence ?? 0) >= 0;
            return (
              <li key={day.day} className="week__day">
                <span
                  className={positive ? "week__bar week__bar--pos" : "week__bar week__bar--neg"}
                  style={{ height: `${height}%` }}
                  aria-hidden="true"
                />
                <span className="week__label">{day.label}</span>
                <span className="visually-hidden">
                  {day.count} analyses, average valence{" "}
                  {day.valence === null ? "unavailable" : day.valence}
                </span>
              </li>
            );
          })}
        </ul>
        <p className="muted-text">
          Average valence per day, from what this browser session analysed. Negative
          days hang below the line.
        </p>
      </section>

      <section className="panel">
        <div className="journal__controls">
          <label className="toggle">
            <input
              type="checkbox"
              checked={includeText}
              onChange={(event) => setIncludeText(event.target.checked)}
            />
            Show the text I analysed
          </label>
          <button type="button" className="button" onClick={exportJson} disabled={items.length === 0}>
            Export JSON
          </button>
        </div>

        {loading && <p className="muted-text">Loading…</p>}
        {error && (
          <p className="banner banner--error" role="alert">
            {error}
          </p>
        )}
        {!loading && items.length === 0 && (
          <p className="muted-text">
            Nothing yet. Analyse something in the Studio and it will appear here.
          </p>
        )}

        <ol className="history">
          {items.map((item) => (
            <li key={item.prediction_id} className="history__item">
              <time className="history__time" dateTime={item.ts}>
                {new Date(item.ts).toLocaleString()}
              </time>
              <span className="history__emotion">
                <span aria-hidden="true">{item.emojis[0]?.char ?? "•"}</span>{" "}
                {item.emotions[0]?.label ?? item.state}
              </span>
              <span
                className={
                  item.vad.valence >= 0
                    ? "history__valence history__valence--pos"
                    : "history__valence history__valence--neg"
                }
              >
                {item.vad.valence.toFixed(2)}
              </span>
              {item.degraded && <span className="tag tag--warn">fallback</span>}
              {item.state === "uncertain" && <span className="tag">uncertain</span>}
              {item.text && <p className="history__text">{item.text}</p>}
            </li>
          ))}
        </ol>

        <p className="muted-text">
          Text is hidden by default and deleted after the retention window by a nightly
          job. Turning on the toggle asks the server for it explicitly.
        </p>

        {feedback && feedback.total > 0 && (
          <p className="feedback-summary">
            <strong>{feedback.total}</strong> verdict{feedback.total === 1 ? "" : "s"} recorded ·{" "}
            <strong>{feedback.correct}</strong> right ·{" "}
            <strong>{feedback.wrong}</strong> wrong
            {feedback.with_correction > 0 && (
              <>
                {" · "}
                <strong>{feedback.with_correction}</strong> with a corrected label
                {feedback.top_corrections.length > 0 && (
                  <span className="muted-text">
                    {" "}
                    (most often → {feedback.top_corrections[0].label})
                  </span>
                )}
              </>
            )}
            <span className="muted-text">
              {" "}
              — stored for a future active-learning pool; nothing is retrained.
            </span>
          </p>
        )}
      </section>

      <p className="disclaimer">
        Estimated from text. Not a measurement of a person's feelings, not a diagnosis.
      </p>
    </div>
  );
}
