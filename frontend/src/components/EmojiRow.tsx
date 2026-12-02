import type { EmojiPick } from "../lib/api";

interface Props {
  emojis: EmojiPick[];
}

/**
 * Emoji are never the only carrier of meaning: every glyph is paired with its
 * emotion label and its CLDR name (spec 7, accessibility).
 */
export default function EmojiRow({ emojis }: Props) {
  if (emojis.length === 0) {
    return null;
  }

  return (
    <section className="panel" aria-labelledby="emoji-heading">
      <h2 id="emoji-heading">Emoji</h2>
      <ul className="emoji-row">
        {emojis.map((pick, index) => (
          <li
            key={pick.char}
            className={index === 0 ? "emoji emoji--primary" : "emoji"}
          >
            <span className="emoji__char" aria-hidden="true">
              {pick.char}
            </span>
            <span className="emoji__meta">
              <span className="emoji__label">
                {pick.label}
                <span className="emoji__score"> · {(pick.score * 100).toFixed(0)}%</span>
              </span>
              <span className="emoji__name">{pick.name}</span>
            </span>
          </li>
        ))}
      </ul>
      {emojis.length > 1 && (
        <p className="muted-text">
          The first is the pick; the others are alternates, because emoji read
          differently across cultures.
        </p>
      )}
    </section>
  );
}
