import { defineConfig } from "vite";

// The built dist/ is committed and served by the engine, so Node is only needed to change the editor.
// `npm run dev` serves the editor on :5173 and proxies the engine's API/WebSocket on :8765.
export default defineConfig({
  base: "./",
  build: { outDir: "dist", emptyOutDir: true, sourcemap: false, chunkSizeWarningLimit: 1500 },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
});
