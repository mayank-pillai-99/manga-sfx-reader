// This repo's detector, reader and linking rules, run in the browser. Mirrors web/export/samples.py step by step.
import cvModule from "@techstark/opencv-js";
import * as ort from "onnxruntime-web/webgpu";
import { area, grow, perimeter, type Point } from "./geometry";
import type { Region } from "./predictions";
import { link } from "./rules";

type Settings = {
  mean: number[]; std: number[]; tokens: string[];
  detector: { zoom: number; cut: number; grow: number; min_score: number };
};
type Models = { cv: typeof cvModule; settings: Settings; detector: ort.InferenceSession; encoder: ort.InferenceSession; decoder: ort.InferenceSession };
type Mat = InstanceType<typeof cvModule.Mat>;

const HEIGHT = 1170; // of a Manga109 page
const SIZE = 224, MAX = 31, START = 2, END = 3, NEVER = [0, 1, START, 4];

/** Round half to even, like Python and OpenCV. */
const rint = (v: number) => Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v);

const say = (message: object) => postMessage(message);

async function download(name: string) {
  const reply = await fetch(`/models/${name}`);
  if (!reply.ok) throw new Error("My models are not on this machine yet. Create them with: python web/export/export.py");
  return new Uint8Array(await reply.arrayBuffer());
}

async function load(): Promise<Models> {
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.logLevel = "error";
  say({ stage: "Loading my models" });
  const [cv, settings, ...files] = await Promise.all([
    openCv(), download("reader.json").then((b) => JSON.parse(new TextDecoder().decode(b)) as Settings),
    ...["detector.onnx", "encoder.onnx", "decoder.onnx"].map(download),
  ]);
  const gpu = "gpu" in navigator && await (navigator as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter().catch(() => null);
  // The detector is large convolutions, which suit a GPU. The reader has 8-bit weights, which suit the processor.
  const detector = await ort.InferenceSession.create(files[0], { executionProviders: gpu ? ["webgpu"] : ["wasm"] });
  const encoder = await ort.InferenceSession.create(files[1], { executionProviders: ["wasm"] });
  const decoder = await ort.InferenceSession.create(files[2], { executionProviders: ["wasm"] });
  return { cv, settings, detector, encoder, decoder };
}

/** Wait for OpenCV to start. Its module has a `then` that returns itself, so awaiting it as it is would never end. */
function openCv(): Promise<typeof cvModule> {
  delete (cvModule as { then?: unknown }).then;
  return new Promise((done) => {
    if (cvModule.Mat) done(cvModule);
    else cvModule.onRuntimeInitialized = () => done(cvModule);
  });
}

function resize(cv: Models["cv"], from: Mat, width: number, height: number, shrink: boolean) {
  const to = new cv.Mat();
  cv.resize(from, to, new cv.Size(width, height), 0, 0, shrink ? cv.INTER_AREA : cv.INTER_LINEAR);
  return to;
}

async function detect({ cv, settings, detector }: Models, page: Mat): Promise<Point[][]> {
  const { zoom, cut, min_score, grow: factor } = settings.detector;
  const big = new cv.Mat();
  cv.resize(page, big, new cv.Size(0, 0), zoom, zoom, cv.INTER_LINEAR);
  const [w, h] = [big.cols, big.rows];
  const [pw, ph] = [Math.ceil(w / 32) * 32, Math.ceil(h / 32) * 32];
  const input = new Float32Array(3 * ph * pw);
  const pixels = big.data;
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        input[(c * ph + y) * pw + x] = (pixels[(y * w + x) * 3 + c] / 255 - settings.mean[c]) / settings.std[c];
  big.delete();
  const output = await detector.run({ page: new ort.Tensor("float32", input, [1, 3, ph, pw]) });
  const map = await output.inside.getData() as Float32Array;

  const prob = new cv.Mat(h, w, cv.CV_32F);
  for (let y = 0; y < h; y++) prob.data32F.set(map.subarray(y * pw, y * pw + w), y * w);
  const binary = new cv.Mat(h, w, cv.CV_8U);
  for (let i = 0; i < w * h; i++) binary.data[i] = prob.data32F[i] > cut ? 1 : 0;
  const contours = new cv.MatVector(), tree = new cv.Mat();
  cv.findContours(binary, contours, tree, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
  const found: Point[][] = [];
  for (let i = 0; i < Math.min(contours.size() as unknown as number, 1000); i++) {
    const contour = contours.get(i), simple = new cv.Mat();
    cv.approxPolyDP(contour, simple, 0.002 * cv.arcLength(contour, true), true);
    const points = Array.from({ length: simple.rows }, (_, k): Point => [simple.data32S[2 * k], simple.data32S[2 * k + 1]]);
    if (points.length >= 4) {
      const polygon = settle(cv, prob, points, min_score, factor);
      if (polygon) found.push(polygon.map(([x, y]) => [clamp(rint(x * page.cols / w), page.cols), clamp(rint(y * page.rows / h), page.rows)]));
    }
    contour.delete(); simple.delete();
  }
  for (const m of [prob, binary, contours, tree]) m.delete();
  return found;
}

const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);

/** Drop a weak or tiny region; grow a good one back to full size. */
function settle(cv: Models["cv"], prob: Mat, points: Point[], minScore: number, factor: number): Point[] | undefined {
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  const box = new cv.Rect(x, y, Math.max(...xs) + 1 - x, Math.max(...ys) + 1 - y);
  const mask = fill(cv, points.map(([a, b]): Point => [a - x, b - y]), box.width, box.height);
  const part = prob.roi(box);
  const score = cv.mean(part, mask)[0];
  part.delete(); mask.delete();
  if (score < minScore) return;
  const grown = grow(points, area(points) * factor / perimeter(points));
  if (grown.length !== 1) return;
  const flat = cv.matFromArray(grown[0].length, 1, cv.CV_32FC2, grown[0].flat());
  const { width, height } = cv.minAreaRect(flat).size;
  flat.delete();
  if (Math.min(width, height) >= 5) return grown[0];
}

function fill(cv: Models["cv"], points: Point[], width: number, height: number) {
  const mask = cv.Mat.zeros(height, width, cv.CV_8U);
  const shape = cv.matFromArray(points.length, 1, cv.CV_32SC2, points.flat().map(rint));
  const list = new cv.MatVector();
  list.push_back(shape);
  cv.fillPoly(mask, list, new cv.Scalar(1));
  shape.delete(); list.delete();
  return mask;
}

/** The region's box squashed to a square, with everything outside the region faded. */
function crop(cv: Models["cv"], page: Mat, polygon: Point[], into: Float32Array) {
  const pad = 0.06 * Math.sqrt(Math.max(area(polygon), 1)) + 1;
  const xs = polygon.map((p) => p[0]), ys = polygon.map((p) => p[1]);
  const x0 = Math.max(Math.min(Math.floor(Math.min(...xs) - pad), page.cols - 2), 0), y0 = Math.max(Math.min(Math.floor(Math.min(...ys) - pad), page.rows - 2), 0);
  const x1 = Math.min(Math.max(Math.ceil(Math.max(...xs) + pad), 2), page.cols), y1 = Math.min(Math.max(Math.ceil(Math.max(...ys) + pad), 2), page.rows);
  const view = page.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0)), patch = view.clone();
  view.delete();
  const mask = cv.Mat.zeros(patch.rows, patch.cols, cv.CV_8U);
  for (const ring of grow(polygon.map(([x, y]): Point => [(x - x0) * 8, (y - y0) * 8]), pad * 8)) {
    const part = fill(cv, ring.map(([x, y]): Point => [x / 8, y / 8]), patch.cols, patch.rows);
    cv.bitwise_or(mask, part, mask);
    part.delete();
  }
  for (let i = 0; i < mask.data.length; i++)
    if (!mask.data[i]) for (let c = 0; c < 3; c++) patch.data[3 * i + c] = 255 - ((255 - patch.data[3 * i + c]) >> 2);
  const square = resize(cv, patch, SIZE, SIZE, Math.min(patch.rows, patch.cols) > SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) for (let c = 0; c < 3; c++) into[c * SIZE * SIZE + i] = square.data[3 * i + c] / 127.5 - 1;
  for (const m of [mask, patch, square]) m.delete();
}

async function read({ cv, settings, encoder, decoder }: Models, page: Mat, polygons: Point[][]) {
  const texts: string[] = [], one = 3 * SIZE * SIZE;
  for (let from = 0; from < polygons.length; from += 8) {
    say({ stage: `Reading ${from + 1} to ${Math.min(from + 8, polygons.length)} of ${polygons.length}` });
    const part = polygons.slice(from, from + 8), n = part.length;
    const crops = new Float32Array(n * one);
    part.forEach((p, i) => crop(cv, page, p, crops.subarray(i * one, (i + 1) * one)));
    const { seen } = await encoder.run({ crops: new ort.Tensor("float32", crops, [n, 3, SIZE, SIZE]) });
    const ids = part.map(() => [START, START]), done = part.map(() => false);
    while (ids[0].length < MAX && done.includes(false)) {
      const input = new ort.Tensor("int64", BigInt64Array.from(ids.flat(), BigInt), [n, ids[0].length]);
      const { scores } = await decoder.run({ ids: input, seen });
      const values = scores.data as Float32Array, width = values.length / n;
      ids.forEach((row, i) => {
        let best = -1;
        for (let k = 0; k < width; k++) if (!NEVER.includes(k) && (best < 0 || values[i * width + k] > values[i * width + best])) best = k;
        row.push(best);
        done[i] ||= best === END;
      });
    }
    for (const row of ids) {
      const end = row.indexOf(END);
      texts.push(row.slice(2, end < 0 ? undefined : end).filter((k) => k > 4).map((k) => settings.tokens[k].replace(/^##/, "")).join(""));
    }
  }
  return texts;
}

let models: Promise<Models> | undefined;

self.onmessage = async ({ data }: MessageEvent<ImageData>) => {
  try {
    models ??= load();
    models.catch(() => { models = undefined; });
    const ready = await models, { cv } = ready;
    say({ stage: "Finding sound effects" });
    const rgba = cv.matFromImageData(data), original = new cv.Mat();
    cv.cvtColor(rgba, original, cv.COLOR_RGBA2RGB);
    rgba.delete();
    const width = Math.max(rint(data.width * HEIGHT / data.height), 32);
    const page = data.height === HEIGHT ? original : resize(cv, original, width, HEIGHT, data.height > HEIGHT);
    const polygons = await detect(ready, page);
    const texts = await read(ready, page, polygons);
    const found: Region[] = polygons.map((polygon, i) => ({ id: String(i), polygon, text: texts[i] }));
    const links = link(found);
    if (page !== original) page.delete();
    original.delete();
    const back = (v: number, scale: number) => Math.round(v * scale * 10) / 10;
    say({ result: { links, regions: found.map((r) => ({ ...r, polygon: r.polygon.map(([x, y]) => [back(x, data.width / width), back(y, data.height / HEIGHT)]) })) } });
  } catch (error) {
    say({ error: error instanceof Error ? error.message : String(error) });
  }
};
