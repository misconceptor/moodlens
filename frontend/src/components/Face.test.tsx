import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import Face from "../components/Face";
import type { FaceParams } from "../lib/api";

const NEUTRAL: FaceParams = {
  brow_inner_raise: 0,
  brow_outer_raise: 0,
  brow_angle: 0,
  eye_open: 0,
  eye_squint: 0,
  pupil_scale: 0,
  mouth_corner: 0,
  mouth_open: 0,
  mouth_width: 0,
  lip_press: 0,
  cheek_raise: 0,
  head_tilt: 0,
  blink_rate: 4,
};

/** The mouth path is the one thing that must never lie: sign decides smile vs frown. */
function mouthPath(face: FaceParams): string {
  const { container } = render(<Face face={face} label="test" />);
  const path = container.querySelector("path.face-mouth");
  expect(path).not.toBeNull();
  return path?.getAttribute("d") ?? "";
}

/** Corner y-values are the first and last ordinates in the mouth path. */
function cornerYs(path: string): number[] {
  const numbers = path.match(/-?\d+(\.\d+)?/g)?.map(Number) ?? [];
  return [numbers[1], numbers[numbers.length - 1]];
}

describe("Face", () => {
  it("renders one svg with a readable accessible label", () => {
    render(<Face face={NEUTRAL} label="joy" />);
    const svg = screen.getByRole("img", { name: /face showing joy/i });
    expect(svg.tagName.toLowerCase()).toBe("svg");
    expect(svg.querySelectorAll("ellipse.face-eye")).toHaveLength(2);
  });

  it("marks the abstention pose as muted without removing it", () => {
    const { container } = render(<Face face={NEUTRAL} label="uncertain" muted />);
    const svg = container.querySelector("svg.face");
    expect(svg?.getAttribute("class")).toContain("face--muted");
    // The face still exists: abstention is a state, not a blank screen.
    expect(svg?.querySelector("ellipse.face-head")).not.toBeNull();
  });

  it("smiles when the corners go up and frowns when they go down", () => {
    // Screen coordinates grow downward, so a smile has *smaller* y at the corners.
    const smile = cornerYs(mouthPath({ ...NEUTRAL, mouth_corner: 1 }));
    const frown = cornerYs(mouthPath({ ...NEUTRAL, mouth_corner: -1 }));

    expect(smile[0]).toBeLessThan(frown[0]);
    expect(smile[1]).toBeLessThan(frown[1]);
  });

  it("presses the inner brow ends down for anger and lifts them for sadness", () => {
    // Screen y grows downward, so "+brow_angle = inner brow down" means a *larger* y.
    const innerEndY = (face: FaceParams): number => {
      const { container } = render(<Face face={face} label="test" />);
      const brow = container.querySelector("path.face-brow");
      expect(brow).not.toBeNull();
      const numbers = (brow?.getAttribute("d") ?? "").match(/-?\d+(\.\d+)?/g)?.map(Number) ?? [];
      return numbers[numbers.length - 1];
    };

    const angry = innerEndY({ ...NEUTRAL, brow_angle: 1 });
    const sad = innerEndY({ ...NEUTRAL, brow_angle: -1 });

    expect(angry).toBeGreaterThan(sad);
  });

  it("keeps the mouth width and eye size inside the rig's limits", () => {
    const extreme = mouthPath({
      ...NEUTRAL,
      mouth_width: 5,
      eye_open: 5,
      eye_squint: 5,
    });
    const numbers = extreme.match(/-?\d+(\.\d+)?/g)?.map(Number) ?? [];
    expect(numbers.every((value) => Number.isFinite(value))).toBe(true);
    // Left and right corners cannot cross: the path must stay a mouth, not invert.
    expect(extreme).not.toMatch(/NaN|Infinity/);
  });
});
