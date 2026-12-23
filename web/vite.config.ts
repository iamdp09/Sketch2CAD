import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The API runs on :8000 (uvicorn api.main:app). The dev server forwards /api to it,
// so the browser talks to one origin.
const API = process.env.SKETCH2CAD_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { "/api": { target: API, changeOrigin: true, timeout: 300_000, proxyTimeout: 300_000 } },
  },
  preview: {
    proxy: { "/api": { target: API, changeOrigin: true, timeout: 300_000, proxyTimeout: 300_000 } },
  },
});
