import { existsSync } from "node:fs";
import type { NextConfig } from "next";

// opencv.js mentions Node's modules but never uses them in a browser.
const empty = { browser: "./app/lib/empty.ts" };

const config: NextConfig = {
  output: "export", // plain files: no server
  trailingSlash: true,
  turbopack: { root: import.meta.dirname, resolveAlias: { fs: empty, path: empty, crypto: empty } },
  // Uploads need the models that web/export/export.py makes. The public site is built without them.
  env: { UPLOADS: existsSync("public/models/tuned-encoder.onnx") ? "on" : "" },
};

export default config;
