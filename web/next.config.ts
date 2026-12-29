import type { NextConfig } from "next";

// opencv.js mentions Node's modules but never uses them in a browser.
const empty = { browser: "./app/lib/empty.ts" };

const config: NextConfig = {
  output: "export", // plain files: no server
  trailingSlash: true,
  turbopack: { root: import.meta.dirname, resolveAlias: { fs: empty, path: empty, crypto: empty } },
};

export default config;
