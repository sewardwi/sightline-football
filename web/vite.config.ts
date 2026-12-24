// `npm run dev` serves the tagger with hot reload and forwards /api to `sightline serve`
// on port 8000; `npm run build` writes web/dist/, which `sightline serve` serves itself.
import { defineConfig } from "vitest/config";

export default defineConfig({
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  // three.js is most of the bundle; the tagger runs locally, so one 570 kB file is fine.
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 1000 },
  test: { include: ["tests/**/*.test.ts"], environment: "node" },
});
