// This repo's detector, reader and linking rules, run in the browser. Mirrors web/export/samples.py step by step.
import cvModule from "@techstark/opencv-js";
import * as ort from "onnxruntime-web/webgpu";
import { area, grow, perimeter } from "./geometry";
import type { Found, Point, Reading, ReaderName } from "./predictions";

type Settings = {
  mean: number[]; std: number[]; tokens: string[];
  detector: { zoom: number; cut: number; grow: number; min_score: number };
};
type Base = { cv: typeof cvModule; settings: Settings; detector: ort.InferenceSession };
type Reader = { encoder: ort.InferenceSession; decoder: ort.InferenceSession };
type Mat = InstanceType<typeof cvModule.Mat>;

const HEIGHT = 1170; // of a Manga109 page
const FLOOR = 0.3; // the lowest confidence the page's slider offers
const SIZE = 224, MAX = 31, START = 2, END = 3, NEVER = [0, 1, START, 4];

/** Round half to even, like Python and OpenCV. */
const rint = (v: number) => Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v);

let turn = 0; // which run the messages belong to
const say = (message: object) => postMessage({ turn, ...message });

async function download(name: string, onPart?: (bytes: number) => void) {
  const reply = await fetch(`/models/${name}`);
  if (!reply.ok || !reply.body) throw new Error("The models could not be loaded. The two sample pages still work without them.");
  const parts: Uint8Array<ArrayBuffer>[] = [];
  for (const body = reply.body.getReader(); ;) {
    const { done, value } = await body.read();
    if (done) break;
    parts.push(value);
    onPart?.(value.length);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

/** Download some models, saying how far along it is. */
async function downloads(what: string, names: string[]) {
  let bytes = 0, told = -1;
  return Promise.all(names.map((name) => download(name, (more) => {
    const now = Math.floor((bytes += more) / 5e6) * 5;
    if (now > told) say({ stage: `Downloading ${what}: ${told = now} MB` });
  })));
}

async function loadBase(): Promise<Base> {
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.logLevel = "error";
  const [cv, settings, [file]] = await Promise.all([
    openCv(), download("reader.json").then((b) => JSON.parse(new TextDecoder().decode(b)) as Settings),
    downloads("the detector, 86 MB", ["detector.onnx"]),
  ]);
  const gpu = "gpu" in navigator && await (navigator as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter().catch(() => null);
  // The detector is large convolutions, which suit a GPU. The readers have 8-bit weights, which suit the processor.
  return { cv, settings, detector: await ort.InferenceSession.create(file, { executionProviders: gpu ? ["webgpu"] : ["wasm"] }) };
}

async function loadReader(name: ReaderName): Promise<Reader> {
  const files = await downloads(name === "tuned" ? "the fine-tuned reader, 119 MB" : "manga-ocr as released, 119 MB", [`${name}-encoder.onnx`, `${name}-decoder.onnx`]);
  const [encoder, decoder] = [await ort.InferenceSession.create(files[0], { executionProviders: ["wasm"] }), await ort.InferenceSession.create(files[1], { executionProviders: ["wasm"] })];
  return { encoder, decoder };
}

/** Load something once. A failed load is tried again next time. */
function once<T>(load: () => Promise<T>) {
  let kept: Promise<T> | undefined;
  return () => {
    kept ??= load();
    kept.catch(() => { kept = undefined; });
    return kept;
  };
}
const base = once(loadBase);
const readers = { tuned: once(() => loadReader("tuned")), released: once(() => loadReader("released")) };

/** Wait for OpenCV to start. Its module has a `then` that returns itself, so awaiting it as it is would never end. */
function openCv(): Promise<typeof cvModule> {
  delete (cvModule as { then?: unknown }).then;
  return new Promise((done) => {
    if (cvModule.Mat) done(cvModule);
    else cvModule.onRuntimeInitialized = () => done(cvModule);
  });
}

function resize(cv: Base["cv"], from: Mat, width: number, height: number, shrink: boolean) {
  const to = new cv.Mat();
  cv.resize(from, to, new cv.Size(width, height), 0, 0, shrink ? cv.INTER_AREA : cv.INTER_LINEAR);
  return to;
}

async function detect({ cv, settings, detector }: Base, page: Mat): Promise<{ polygon: Point[]; score: number }[]> {
  const { zoom, cut, grow: factor } = settings.detector;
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
  const found: { polygon: Point[]; score: number }[] = [];
  for (let i = 0; i < Math.min(contours.size() as unknown as number, 1000); i++) {
    const contour = contours.get(i), simple = new cv.Mat();
    cv.approxPolyDP(contour, simple, 0.002 * cv.arcLength(contour, true), true);
    const points = Array.from({ length: simple.rows }, (_, k): Point => [simple.data32S[2 * k], simple.data32S[2 * k + 1]]);
    if (points.length >= 4) {
      const kept = settle(cv, prob, points, factor);
      if (kept) found.push({ score: kept.score, polygon: kept.polygon.map(([x, y]) => [clamp(rint(x * page.cols / w), page.cols), clamp(rint(y * page.rows / h), page.rows)]) });
    }
    contour.delete(); simple.delete();
  }
  for (const m of [prob, binary, contours, tree]) m.delete();
  return found;
}

const clamp = (v: number, max: number) => Math.min(Math.max(v, 0), max);

/** Drop a weak or tiny region; grow a good one back to full size. */
function settle(cv: Base["cv"], prob: Mat, points: Point[], factor: number): { polygon: Point[]; score: number } | undefined {
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const [x, y] = [Math.min(...xs), Math.min(...ys)];
  const box = new cv.Rect(x, y, Math.max(...xs) + 1 - x, Math.max(...ys) + 1 - y);
  const mask = fill(cv, points.map(([a, b]): Point => [a - x, b - y]), box.width, box.height);
  const part = prob.roi(box);
  const score = cv.mean(part, mask)[0];
  part.delete(); mask.delete();
  if (score < FLOOR) return;
  const grown = grow(points, area(points) * factor / perimeter(points));
  if (grown.length !== 1) return;
  const flat = cv.matFromArray(grown[0].length, 1, cv.CV_32FC2, grown[0].flat());
  const { width, height } = cv.minAreaRect(flat).size;
  flat.delete();
  if (Math.min(width, height) >= 5) return { polygon: grown[0], score };
}

function fill(cv: Base["cv"], points: Point[], width: number, height: number) {
  const mask = cv.Mat.zeros(height, width, cv.CV_8U);
  const shape = cv.matFromArray(points.length, 1, cv.CV_32SC2, points.flat().map(rint));
  const list = new cv.MatVector();
  list.push_back(shape);
  cv.fillPoly(mask, list, new cv.Scalar(1));
  shape.delete(); list.delete();
  return mask;
}

/** The region's box squashed to a square, with everything outside the region faded. */
function crop(cv: Base["cv"], page: Mat, polygon: Point[], into: Float32Array) {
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

async function read({ cv, settings }: Base, { encoder, decoder }: Reader, page: Mat, polygons: Point[][], who: string) {
  const readings: Reading[] = [], one = 3 * SIZE * SIZE;
  for (let from = 0; from < polygons.length; from += 8) {
    say({ stage: `${who} is reading ${from + 1} to ${Math.min(from + 8, polygons.length)} of ${polygons.length}` });
    const part = polygons.slice(from, from + 8), n = part.length;
    const crops = new Float32Array(n * one);
    part.forEach((p, i) => crop(cv, page, p, crops.subarray(i * one, (i + 1) * one)));
    const { seen } = await encoder.run({ crops: new ort.Tensor("float32", crops, [n, 3, SIZE, SIZE]) });
    const ids = part.map(() => [START, START]), done = part.map(() => false), sure = part.map((): number[] => []);
    while (ids[0].length < MAX && done.includes(false)) {
      const input = new ort.Tensor("int64", BigInt64Array.from(ids.flat(), BigInt), [n, ids[0].length]);
      const { scores } = await decoder.run({ ids: input, seen });
      const values = scores.data as Float32Array, width = values.length / n;
      ids.forEach((row, i) => {
        let best = -1;
        for (let k = 0; k < width; k++) if (!NEVER.includes(k) && (best < 0 || values[i * width + k] > values[i * width + best])) best = k;
        row.push(best);
        if (!done[i] && best > 4) {
          let total = 0;
          for (let k = 0; k < width; k++) if (!NEVER.includes(k)) total += Math.exp(values[i * width + k] - values[i * width + best]);
          sure[i].push(1 / total);
        }
        done[i] ||= best === END;
      });
    }
    ids.forEach((row, i) => {
      const end = row.indexOf(END);
      readings.push({ sure: sure[i], text: row.slice(2, end < 0 ? undefined : end).filter((k) => k > 4).map((k) => settings.tokens[k].replace(/^##/, "")).join("") });
    });
  }
  return readings;
}

type Job = { turn: number; image?: ImageData; reader: ReaderName };
let last: { page: Mat; found: { polygon: Point[]; score: number }[]; scale: [number, number] } | undefined;

/** With an image: find its sound effects and read them. Without one: read the same regions with the other reader. */
async function run({ image, reader }: Job): Promise<Found[]> {
  const ready = await base(), { cv } = ready;
  const model = await readers[reader]();
  let detect_ms = 0;
  if (image) {
    say({ stage: "Finding sound effects" });
    const start = performance.now();
    const rgba = cv.matFromImageData(image), original = new cv.Mat();
    cv.cvtColor(rgba, original, cv.COLOR_RGBA2RGB);
    rgba.delete();
    const width = Math.max(rint(image.width * HEIGHT / image.height), 32);
    const page = image.height === HEIGHT ? original : resize(cv, original, width, HEIGHT, image.height > HEIGHT);
    if (page !== original) original.delete();
    last?.page.delete();
    last = undefined;
    const found = await detect(ready, page);
    last = { page, found, scale: [image.width / width, image.height / HEIGHT] };
    detect_ms = performance.now() - start;
  }
  if (!last) throw new Error("Open a page first.");
  const { page, found, scale } = last, start = performance.now();
  const readings = await read(ready, model, page, found.map((f) => f.polygon), reader === "tuned" ? "The fine-tuned reader" : "manga-ocr as released");
  say({ timing: { detect_ms, read_ms: performance.now() - start, regions: found.length, gpu: "gpu" in navigator, threads: ort.env.wasm.numThreads } });
  const back = (v: number, by: number) => Math.round(v * by * 10) / 10;
  return found.map(({ polygon, score }, i) => ({
    id: String(i), score, readings: { [reader]: readings[i] }, polygon: polygon.map(([x, y]) => [back(x, scale[0]), back(y, scale[1])]),
  }));
}

let queue: Promise<unknown> = Promise.resolve();
let newest = 0;
self.onmessage = ({ data }: MessageEvent<Job>) => {
  newest = data.turn;
  queue = queue.then(async () => {
    if (data.turn !== newest) return; // another page was opened meanwhile
    turn = data.turn;
    try {
      say({ reader: data.reader, found: await run(data) });
    } catch (error) {
      say({ error: error instanceof Error ? error.message : String(error) });
      newest = 0; // don't try the second reader on a page that failed
    }
  });
};
