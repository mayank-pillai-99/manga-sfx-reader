// Copy the ONNX runtime's WebAssembly files to where the browser can fetch them. Without models there is nothing to run.
import { cpSync, existsSync, mkdirSync } from "node:fs";

if (existsSync("public/models/tuned-encoder.onnx")) {
  mkdirSync("public/ort", { recursive: true });
  for (const kind of ["", ".asyncify"])
    for (const end of ["wasm", "mjs"])
      cpSync(`node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded${kind}.${end}`, `public/ort/ort-wasm-simd-threaded${kind}.${end}`);
}
