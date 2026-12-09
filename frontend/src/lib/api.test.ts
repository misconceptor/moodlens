import { afterEach, describe, expect, it, vi } from "vitest";
import { analyze, ApiError } from "../lib/api";
import { clamp } from "../lib/spring";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("api client", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("posts the text to the analyze endpoint and returns the parsed body", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ state: "confident", emotions: [] }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await analyze("hello", false);

    expect(result).toMatchObject({ state: "confident" });
    const [path, init] = fetchMock.mock.calls[0];
    expect(path).toBe("/api/v1/analyze");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toMatchObject({ text: "hello", explain: false });
  });

  it("raises ApiError carrying the server detail on a 4xx", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: "rate limit exceeded" }, 429)),
    );

    const error = await analyze("hello").catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(429);
    expect((error as ApiError).message).toContain("rate limit exceeded");
  });

  it("keeps the status line when the error body is not JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("<html>500</html>", { status: 500 })),
    );

    const error = (await analyze("hello").catch((caught: unknown) => caught)) as ApiError;

    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(500);
    expect(error.message).toContain("500");
  });
});

describe("clamp", () => {
  it("passes values through inside the range", () => {
    expect(clamp(0.5, 0, 1)).toBe(0.5);
  });

  it("pins values outside the range, which is what keeps the rig drawable", () => {
    expect(clamp(-3, 0, 1)).toBe(0);
    expect(clamp(4, 0, 1)).toBe(1);
  });
});
