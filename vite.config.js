import { defineConfig } from "vite";

export default defineConfig({
  root: ".",
  base: "/static/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: { input: "static/index.html" },
  },
});
