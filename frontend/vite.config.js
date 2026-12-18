import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// /api ko backend pe proxy: browser ke liye same-origin (production me IIS yahi karega),
// isliye refresh-token cookie aur CORS ki dikkat nahi.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.VITE_BACKEND_URL || "http://localhost:8000", changeOrigin: false },
    },
  },
});
