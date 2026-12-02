import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies to the FastAPI app so the browser sees one origin and
// the session cookie works without CORS gymnastics.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
});
