import { defineConfig } from "vite";
import { tanstackStart } from "@tanstack/react-start/plugin/vite";
import viteReact from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import viteTsConfigPaths from "vite-tsconfig-paths";

export default defineConfig(({ command }) => ({
  server: {
    host: "::",
    port: 8080,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
  resolve: {
    alias: {
      "@": `${process.cwd()}/src`,
    },
    dedupe: [
      "react",
      "react-dom",
      "react/jsx-runtime",
      "react/jsx-dev-runtime",
      "@tanstack/react-query",
      "@tanstack/query-core",
    ],
  },
  environments: {
    client: {
      build: {
        rolldownOptions: {
          output: {
            codeSplitting: {
              groups: [
                {
                  name: "vendor-react",
                  test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/,
                  priority: 40,
                },
                {
                  name: "vendor-tanstack",
                  test: /node_modules[\\/]@tanstack[\\/]/,
                  priority: 30,
                },
                {
                  name: "vendor-motion",
                  test: /node_modules[\\/](motion|motion-dom|motion-utils|framer-motion)[\\/]/,
                  priority: 25,
                },
                {
                  name: "vendor-ui",
                  test: /node_modules[\\/](@radix-ui|cmdk|@floating-ui|lucide-react|sonner)[\\/]/,
                  priority: 20,
                },
              ],
            },
          },
        },
      },
    },
  },
  plugins: [
    tailwindcss(),
    viteTsConfigPaths({ projects: ["./tsconfig.json"] }),
    tanstackStart({
      ...(command === "build"
        ? { spa: { enabled: true, prerender: { outputPath: "/index.html" } } }
        : {}),
    }),
    viteReact(),
  ],
}));
