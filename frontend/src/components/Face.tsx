import type { FaceParams } from "../lib/api";
import { clamp, useBlink, useReducedMotion, useSmoothedFace } from "../lib/spring";

interface FaceProps {
  face: FaceParams;
  /** Human-readable expression name, used for the accessible label. */
  label: string;
  /** Dims the face when the answer is "uncertain". */
  muted?: boolean;
}

/**
 * The 12-parameter rig, rendered as plain SVG (spec 5.3): deterministic, ~4 KB,
 * renders identically in a headless screenshot, and the same parameters always
 * produce the same markup.
 *
 * Sign conventions match backend/app/mapping/emotions_to_face.yaml:
 *   +mouth_corner = corners up, +brow_angle = inner brow down (angry),
 *   +head_tilt = tilt to the viewer's right.
 */
export default function Face({ face, label, muted = false }: FaceProps) {
  const reduced = useReducedMotion();
  const smooth = useSmoothedFace(face, reduced);
  const eyelid = useBlink(smooth.blink_rate, reduced);

  const tilt = smooth.head_tilt * 12;

  // Brows: inner end rises with brow_inner_raise, outer with brow_outer_raise,
  // and brow_angle pulls the inner end *down* (angry) or up (sad).
  const innerDy = -8 * smooth.brow_inner_raise + 6 * smooth.brow_angle;
  const outerDy = -8 * smooth.brow_outer_raise;
  const leftBrow = `M 66 ${82 + outerDy} Q 80 ${78 + (innerDy + outerDy) / 2} 92 ${82 + innerDy}`;
  const rightBrow = `M 134 ${82 + outerDy} Q 120 ${78 + (innerDy + outerDy) / 2} 108 ${82 + innerDy}`;

  const eyeRy = clamp(10 * (1 + 0.8 * smooth.eye_open) - 5 * smooth.eye_squint, 1.2, 17) * eyelid;
  const pupilR = clamp(4.2 * (1 + 0.6 * smooth.pupil_scale), 1.8, 6.5);
  const cheekLift = smooth.cheek_raise * 4;

  const width = clamp(42 * (1 + 0.35 * smooth.mouth_width), 16, 70);
  // Screen coords: y grows downward, so a smile means corners ABOVE the base line
  // and the curve dipping below it in the middle.
  const baseY = 146;
  const cornerY = baseY - 14 * smooth.mouth_corner;
  const open = clamp(
    18 * smooth.mouth_open * (1 - 0.6 * Math.max(smooth.lip_press, 0)),
    0.4,
    24,
  );
  const controlY = baseY + open * 0.45;
  const left = 100 - width / 2;
  const right = 100 + width / 2;

  const upper = `M ${left} ${cornerY} C ${100 - width / 4} ${controlY} ${100 + width / 4} ${controlY} ${right} ${cornerY}`;
  const mouth =
    smooth.mouth_open > 0.12
      ? `${upper} C ${100 + width / 4} ${controlY + open} ${100 - width / 4} ${controlY + open} ${left} ${cornerY} Z`
      : upper;

  const className = ["face", muted ? "face--muted" : ""].filter(Boolean).join(" ");

  return (
    <svg
      className={className}
      viewBox="0 0 200 220"
      role="img"
      aria-label={`Animated face showing ${label}`}
    >
      <g transform={`rotate(${tilt.toFixed(2)} 100 112)`}>
        <ellipse className="face-head" cx="100" cy="112" rx="62" ry="72" />

        <ellipse
          className="face-cheek"
          cx="66"
          cy={136 - cheekLift}
          rx="11"
          ry="5.5"
          opacity={(0.15 + 0.45 * Math.max(smooth.cheek_raise, 0)).toFixed(3)}
        />
        <ellipse
          className="face-cheek"
          cx="134"
          cy={136 - cheekLift}
          rx="11"
          ry="5.5"
          opacity={(0.15 + 0.45 * Math.max(smooth.cheek_raise, 0)).toFixed(3)}
        />

        <path className="face-brow" d={leftBrow} />
        <path className="face-brow" d={rightBrow} />

        <ellipse className="face-eye" cx="78" cy="104" rx="12" ry={eyeRy} />
        <circle className="face-pupil" cx="78" cy="104" r={pupilR} />
        <ellipse className="face-eye" cx="122" cy="104" rx="12" ry={eyeRy} />
        <circle className="face-pupil" cx="122" cy="104" r={pupilR} />

        <path className="face-mouth" d={mouth} />
      </g>
    </svg>
  );
}
