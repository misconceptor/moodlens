interface Props {
  values: number[];
  index: number;
  onSelect: (index: number) => void;
}

/**
 * Valence curve for arc mode (spec 7 /arc): one point per sentence, in [-1, 1].
 * Clicking a point scrubs the face to that sentence.
 */
export default function ValenceChart({ values, index, onSelect }: Props) {
  if (values.length === 0) return null;

  const width = 640;
  const height = 140;
  const padding = 16;
  const step = values.length > 1 ? (width - padding * 2) / (values.length - 1) : 0;
  const y = (value: number) =>
    padding + ((1 - (value + 1) / 2) * (height - padding * 2));

  const points = values.map((value, i) => [
    padding + step * i,
    y(value),
  ]) as [number, number][];

  const line = points.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join(" ");
  const area = [
    `M ${points[0][0].toFixed(1)} ${(height - padding).toFixed(1)}`,
    `L ${points.map(([px, py]) => `${px.toFixed(1)} ${py.toFixed(1)}`).join(" L ")}`,
    `L ${points[points.length - 1][0].toFixed(1)} ${(height - padding).toFixed(1)}`,
    "Z",
  ].join(" ");

  const zeroLine = y(0);

  return (
    <figure className="chart">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Valence over sentences, from negative at the bottom to positive at the top"
      >
        <line
          className="chart__zero"
          x1={padding}
          x2={width - padding}
          y1={zeroLine}
          y2={zeroLine}
        />
        <path className="chart__area" d={area} />
        <polyline className="chart__line" points={line} />

        {points.map(([px, py], i) => (
          <g key={i}>
            <circle
              className={i === index ? "chart__dot chart__dot--active" : "chart__dot"}
              cx={px}
              cy={py}
              r={i === index ? 7 : 4}
            />
            <rect
              className="chart__hit"
              x={px - Math.max(step / 2, 8)}
              y={0}
              width={Math.max(step, 16)}
              height={height}
              onClick={() => onSelect(i)}
            >
              <title>{`Sentence ${i + 1}: valence ${values[i].toFixed(2)}`}</title>
            </rect>
          </g>
        ))}
      </svg>
      <figcaption className="muted-text">
        Valence per sentence (top = positive). Click a point to scrub the face.
      </figcaption>
    </figure>
  );
}
