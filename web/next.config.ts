import type { NextConfig } from "next";

// opencv.js mentions Node's modules but never uses them in a browser.
const empty = { browser: "./app/lib/empty.ts" };

const config: NextConfig = {
  turbopack: { root: import.meta.dirname, resolveAlias: { fs: empty, path: empty, crypto: empty } },
  // These two headers let the reader use several processor cores.
  headers: async () => [{
    source: "/:path*",
    headers: [
      { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
      { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
    ],
  }],
};

export default config;
