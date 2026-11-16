import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import path from "node:path";

// El arnés cubre `lib/` (lógica que puede mentir) y los pocos componentes con
// ramas de verdad. Lo puramente presentacional no lleva test.
export default defineConfig({
    plugins: [react()],
    resolve: {
        alias: { "@": path.resolve(import.meta.dirname, ".") },
    },
    test: {
        environment: "jsdom",
        include: ["lib/**/*.test.{ts,tsx}", "components/**/*.test.{ts,tsx}"],
        exclude: ["node_modules/**", ".next/**"],
    },
});
