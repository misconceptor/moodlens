import type { ExplanationToken } from "../lib/api";

interface Props {
  tokens: ExplanationToken[];
  /** Which explanation produced the weights, shown honestly to the user. */
  method: "lexicon" | "integrated-gradients" | "unknown";
}

/**
 * "Why" view: which words moved the top label. Weights are signed and normalised,
 * so the bar is proportional to contribution, not probability.
 */
export default function Heatmap({ tokens, method }: Props) {
  if (tokens.length === 0) {
    return (
      <section className="panel" aria-labelledby="why-heading">
        <h2 id="why-heading">Why</h2>
        <p className="muted-text">
          No words stood out for this text
          {method === "integrated-gradients"
            ? " — the model read the sentence as a whole."
            : "."}
        </p>
      </section>
    );
  }

  const peak = Math.max(...tokens.map((token) => Math.abs(token.weight)));

  return (
    <section className="panel" aria-labelledby="why-heading">
      <h2 id="why-heading">Why</h2>
      <p className="muted-text">
        {method === "integrated-gradients"
          ? "Integrated gradients over input embeddings: how much each word pushed the top label."
          : "Exact decomposition of the lexicon scorer: which words raised the top label."}
      </p>
      <ul className="heatmap">
        {tokens.map((token) => {
          const strength = peak === 0 ? 0 : Math.abs(token.weight) / peak;
          const direction = token.weight >= 0 ? "up" : "down";
          return (
            <li
              key={`${token.token}-${token.weight}`}
              className={`heatmap__token heatmap__token--${direction}`}
              style={{ opacity: 0.35 + 0.65 * strength }}
              title={`${token.token}: ${token.weight > 0 ? "+" : ""}${token.weight}`}
            >
              {token.token}
              <span className="visually-hidden">
                {" "}
                weight {token.weight > 0 ? "plus" : "minus"} {Math.abs(token.weight).toFixed(2)}
              </span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
