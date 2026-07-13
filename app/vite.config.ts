import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Static, client-side single-page app. `base: "./"` keeps the built dist/
// portable so it can be served from any path or opened by a static host.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
