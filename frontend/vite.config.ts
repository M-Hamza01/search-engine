import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "node:path";

// Vite config — https://vitejs.dev/config/
// The web app talks to the Python backend through /api. In development Vite forwards
// those requests to the backend (default http://127.0.0.1:8000, override with API_URL).
const api = { "/api": process.env.API_URL || "http://127.0.0.1:8000" };

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  server: { port: Number(process.env.PORT) || 5173, proxy: api },
  preview: { proxy: api },
});
