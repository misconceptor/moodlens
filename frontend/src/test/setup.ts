import "@testing-library/jest-dom/vitest";

// jsdom has no matchMedia, and the app asks it for prefers-reduced-motion on mount. Stubbing
// it here keeps the components unmodified and makes the "reduced motion" branch testable.
if (!window.matchMedia) {
  window.matchMedia = ((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => {},
    removeEventListener: () => {},
    addListener: () => {},
    removeListener: () => {},
    dispatchEvent: () => false,
  })) as unknown as typeof window.matchMedia;
}
