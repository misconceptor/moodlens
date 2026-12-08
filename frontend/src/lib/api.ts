/** Typed client for the MoodLens API. Mirrors backend/app/api/schemas.py. */

export type PredictionState = "confident" | "uncertain" | "guardrail";

export interface EmotionScore {
  label: string;
  prob: number;
}

export interface Vad {
  valence: number;
  arousal: number;
}

export interface EmojiPick {
  char: string;
  name: string;
  score: number;
  label: string;
}

export interface FaceParams {
  brow_inner_raise: number;
  brow_outer_raise: number;
  brow_angle: number;
  eye_open: number;
  eye_squint: number;
  pupil_scale: number;
  mouth_corner: number;
  mouth_open: number;
  mouth_width: number;
  lip_press: number;
  cheek_raise: number;
  head_tilt: number;
  blink_rate: number;
}

export interface ExplanationToken {
  token: string;
  weight: number;
}

export interface Support {
  message: string;
  resources: { region: string; text: string }[];
}

export interface OodFlag {
  flagged: boolean;
  score: number;
  threshold: number;
  signal: string;
}

export interface Analysis {
  prediction_id: string;
  model_version: string;
  mapping_version: string;
  degraded: boolean;
  language: string;
  state: PredictionState;
  emotions: EmotionScore[];
  vad: Vad;
  emojis: EmojiPick[];
  face: FaceParams;
  explanation: ExplanationToken[];
  latency_ms: number;
  support: Support | null;
  ood: OodFlag | null;
}

export interface ArcSentence {
  index: number;
  text: string;
  state: PredictionState;
  emotions: EmotionScore[];
  vad: Vad;
  emojis: EmojiPick[];
  face: FaceParams;
}

export interface ArcDone {
  prediction_id: string;
  model_version: string;
  mapping_version: string;
  degraded: boolean;
  latency_ms: number;
  sentences: number;
  truncated: boolean;
  sentence_ids: string[];
}

export interface HistoryItem {
  prediction_id: string;
  ts: string;
  state: PredictionState;
  emotions: EmotionScore[];
  vad: Vad;
  face: FaceParams;
  emojis: EmojiPick[];
  explanation: ExplanationToken[];
  model_version: string;
  mapping_version: string;
  latency_ms: number;
  degraded: boolean;
  text: string | null;
}

export interface ModelInfo {
  model_version: string;
  mapping_version: string;
  degraded: boolean;
  fallback_reason: string;
  predictor: Record<string, unknown>;
  labels: string[];
  archetypes: string[];
  emotion_to_archetype: Record<string, string>;
  rig_params: string[];
  emojis: Record<string, { char: string; name: string; rationale: string }[]>;
  explanation: Record<string, unknown>;
  limits: Record<string, number>;
  card: { disclaimer: string; limitations: string };
  retention_days: number;
}

/** Empty but neutral face: what the UI shows before the first result. */
export const NEUTRAL_FACE: FaceParams = {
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

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (body.detail) detail = JSON.stringify(body.detail);
    } catch {
      /* keep the status line */
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

export function analyze(text: string, explain = true): Promise<Analysis> {
  return request<Analysis>("/api/v1/analyze", {
    method: "POST",
    body: JSON.stringify({ text, mode: "single", explain }),
  });
}

export function fetchModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/api/v1/model-info");
}

export function fetchHistory(includeText = false): Promise<HistoryItem[]> {
  const query = includeText ? "?include_text=true" : "";
  return request<HistoryItem[]>(`/api/v1/history${query}`);
}

export interface FeedbackSummary {
  correct: number;
  wrong: number;
  total: number;
  with_correction: number;
  top_corrections: { label: string; count: number }[];
}

export function fetchFeedbackSummary(): Promise<FeedbackSummary> {
  return request<FeedbackSummary>("/api/v1/feedback/summary");
}

export function sendFeedback(
  predictionId: string,
  verdict: "correct" | "wrong",
  correctedLabel?: string,
): Promise<{ accepted: boolean }> {
  return request("/api/v1/feedback", {
    method: "POST",
    body: JSON.stringify({
      prediction_id: predictionId,
      verdict,
      corrected_label: correctedLabel ?? null,
    }),
  });
}

interface StreamHandlers {
  onSentence: (sentence: ArcSentence) => void;
  onDone: (done: ArcDone) => void;
  onGuardrail: (support: Support) => void;
}

/**
 * POST + ReadableStream instead of EventSource: EventSource cannot send a body,
 * and the paragraph is the body.
 */
export async function streamArc(
  text: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/v1/analyze/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, mode: "arc", explain: false }),
    signal,
  });
  if (!response.ok || !response.body) {
    throw new ApiError(`stream failed: ${response.status}`, response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatchFrame(frame, handlers);
      boundary = buffer.indexOf("\n\n");
    }
  }
}

function dispatchFrame(frame: string, handlers: StreamHandlers): void {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event: ")) event = line.slice(7).trim();
    else if (line.startsWith("data: ")) dataLines.push(line.slice(6));
  }
  if (dataLines.length === 0) return;
  const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;

  if (event === "sentence") handlers.onSentence(payload as unknown as ArcSentence);
  else if (event === "done") handlers.onDone(payload as unknown as ArcDone);
  else if (event === "guardrail") handlers.onGuardrail(payload.support as Support);
}
