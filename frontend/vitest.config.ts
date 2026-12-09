import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// jsdom because the components render SVG and read layout-ish attributes; the setup file
// adds jest-dom matchers so assertions read like expectations, not like DOM plumbing.
export default defineConfig({
  plugins: [react()],
  test: {
    environment: "happy-dom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    coverage: {
      provider: "v8",
      reporter: ["text"],
      include: ["src/**/*.{ts,tsx}"],
      exclude: ["src/**/*.test.{ts,tsx}", "src/test/**", "src/main.tsx"],
    },
  },
});
