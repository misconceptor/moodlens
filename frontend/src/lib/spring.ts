import { useEffect, useRef, useState } from "react";
import type { FaceParams } from "./api";

/**
 * Critically damped spring, per parameter (spec 5.1: "smoothed client-side
 * (~150 ms) so the face never snaps").
 *
 * omega = 2*pi / 0.15 s, so stiffness = omega^2 and critical damping is
 * 2*sqrt(stiffness). Values are integrated with a clamped dt so a background tab
 * (or a 5-second GC pause) cannot explode the integrator into garbage poses.
 */
const OMEGA = (2 * Math.PI) / 0.15;
const STIFFNESS = OMEGA * OMEGA;
const DAMPING = 2 * Math.sqrt(STIFFNESS);

const POSE_KEYS = [
  "brow_inner_raise",
  "brow_outer_raise",
  "brow_angle",
  "eye_open",
  "eye_squint",
  "pupil_scale",
  "mouth_corner",
  "mouth_open",
  "mouth_width",
  "lip_press",
  "cheek_raise",
  "head_tilt",
] as const;

export function useReducedMotion(): boolean {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(
    () => typeof window !== "undefined" && !!window.matchMedia?.(query).matches,
  );

  useEffect(() => {
    const media = window.matchMedia?.(query);
    if (!media) return;
    const update = () => setReduced(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return reduced;
}

export function useSmoothedFace(target: FaceParams, reduced: boolean): FaceParams {
  const [face, setFace] = useState<FaceParams>(target);
  const current = useRef<FaceParams>({ ...target });
  const velocity = useRef<Record<string, number>>({});
  const goal = useRef<FaceParams>(target);
  goal.current = target;

  useEffect(() => {
    if (reduced) {
      current.current = { ...goal.current };
      setFace({ ...goal.current });
      return;
    }

    let frame = 0;
    let last = performance.now();

    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;

      const next = { ...current.current };
      let moving = false;

      for (const key of POSE_KEYS) {
        const x = next[key];
        const v = velocity.current[key] ?? 0;
        const acceleration = -STIFFNESS * (x - goal.current[key]) - DAMPING * v;
        const nextVelocity = v + acceleration * dt;
        const nextValue = x + nextVelocity * dt;
        velocity.current[key] = nextVelocity;
        next[key] = nextValue;
        if (Math.abs(nextValue - goal.current[key]) > 0.001 || Math.abs(nextVelocity) > 0.001) {
          moving = true;
        }
      }
      next.blink_rate = goal.current.blink_rate;

      current.current = next;
      setFace(next);
      if (moving) frame = requestAnimationFrame(tick);
    };

    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, reduced]);

  return face;
}

/**
 * Blink timer: blinks per 10 s -> interval, with a short closing period.
 * Returns an eyelid multiplier (1 = open, 0.05 = closed).
 */
export function useBlink(blinkRate: number, reduced: boolean): number {
  const [eyelid, setEyelid] = useState(1);

  useEffect(() => {
    if (reduced) {
      setEyelid(1);
      return;
    }
    const perTenSeconds = Math.max(blinkRate, 0.5);
    const interval = 10_000 / perTenSeconds;

    let nextBlink: number | undefined;
    let reopen: number | undefined;
    const schedule = () => {
      nextBlink = window.setTimeout(() => {
        setEyelid(0.05);
        reopen = window.setTimeout(() => setEyelid(1), 110);
        schedule();
      }, interval);
    };
    schedule();

    return () => {
      if (nextBlink !== undefined) window.clearTimeout(nextBlink);
      if (reopen !== undefined) window.clearTimeout(reopen);
    };
  }, [blinkRate, reduced]);

  return eyelid;
}

export function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}
