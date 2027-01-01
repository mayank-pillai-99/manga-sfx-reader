"use client";

import { type ChangeEvent, type CSSProperties, type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { FocusLines } from "./focus";
import { compare, type Compared, type Status } from "./lib/compare";
import { type Correction, loadLog, saveLog } from "./lib/corrections";
import { centre, type Found, type PagePrediction, type ReaderName, type Region, toWords, type Word } from "./lib/predictions";
import { settle } from "./lib/rules";
import { type Shown, Trace } from "./trace";

type Page = { name: string; url: string; pixels: OffscreenCanvas; width: number; height: number };
type FromWorker = { turn: number; stage?: string; error?: string; reader?: ReaderName; found?: Found[]; timing?: object };

const SAMPLES = [
  { file: "blackjack-vol1-p39.jpg", label: "Manga page" },
  { file: "drawn.png", label: "Unfamiliar lettering" },
];
const NAMES: Record<Shown, string> = { tuned: "Fine-tuned", released: "As released", baseline: "COO authors" };
const ABOUT: Record<Shown, string> = {
  tuned: "This project's detector, manga-ocr fine-tuned on sound effects, and joining rules.",
  released: "The same regions and rules, read by manga-ocr before fine-tuning.",
  baseline: "The COO authors' own detector, reader and linker. These results were computed beforehand: the models are too large for a browser, so they only appear on the two sample pages.",
};
const STATUS: Record<Status, string> = { same: "Same in both", reads: "Read differently", only: "Only this one found it" };
const CONFIDENCE = 0.65, OVERLAP = 1, FLOOR = 0.3; // the values used for every published number, and the lowest on offer
const MAX_HEIGHT = 3000;
const UPLOADS = process.env.UPLOADS === "on"; // see next.config.ts

/** The page's pixels, upright and at a sensible size, and the original file to show on screen. */
async function openPage(file: Blob, name: string): Promise<Page> {
  const bitmap = await createImageBitmap(file).catch(() => { throw new Error(`${name} could not be opened as an image.`); });
  const scale = Math.min(1, MAX_HEIGHT / bitmap.height);
  const canvas = new OffscreenCanvas(Math.max(Math.round(bitmap.width * scale), 1), Math.max(Math.round(bitmap.height * scale), 1));
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return { name, url: URL.createObjectURL(file), pixels: canvas, width: canvas.width, height: canvas.height };
}

export default function Home() {
  const [page, setPage] = useState<Page>();
  const [found, setFound] = useState<Found[]>();
  const [saved, setSaved] = useState<PagePrediction>();
  const [stage, setStage] = useState("");
  const [error, setError] = useState("");
  const [against, setAgainst] = useState<"released" | "baseline">("baseline");
  const [mine, setMine] = useState(true);
  const [confidence, setConfidence] = useState(CONFIDENCE);
  const [overlap, setOverlap] = useState(OVERLAP);
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [log, setLog] = useState<Correction[]>([]);
  const [hovered, setHovered] = useState<string>();
  const [traced, setTraced] = useState<string>();
  const worker = useRef<Worker>(undefined);
  const turn = useRef(0);
  const trace = useRef<HTMLDivElement>(null);

  const sample = SAMPLES.some((s) => s.file === page?.name);
  const other = sample ? against : "released";
  const shown: Shown = mine ? "tuned" : other;

  const start = (next: Page) => {
    setPage((old) => { if (old) URL.revokeObjectURL(old.url); return next; });
    setFound(undefined);
    setSaved(undefined);
    setEdits({});
    setTraced(undefined);
    setError("");
    setStage("");
  };

  const openSample = async (file: string) => {
    const mine = turn.current += 1;
    try {
      const [image, results] = await Promise.all([
        fetch(`/samples/${file}`).then((r) => r.blob()),
        fetch(`/samples/${file.replace(/\.\w+$/, "")}.json`).then((r) => r.json()),
      ]);
      const next = await openPage(image, file);
      if (turn.current !== mine) return;
      start(next);
      setFound(results.found);
      setSaved(results.baseline);
    } catch (e) {
      if (turn.current === mine) setError(e instanceof Error ? e.message : String(e));
    }
  };

  /** Run the detector and both readers here, in the visitor's browser. */
  const run = (target: Page) => {
    const mine = turn.current += 1; // a later page or run makes this one's answers stale
    setFound(undefined);
    setEdits({});
    setTraced(undefined);
    setError("");
    setStage("Starting");
    const current = worker.current ??= new Worker(new URL("./lib/reader.worker.ts", import.meta.url), { type: "module" });
    current.onmessage = ({ data }: MessageEvent<FromWorker>) => {
      if (data.turn !== turn.current) return;
      if (data.timing) console.debug("timing", JSON.stringify(data.timing));
      if (data.stage) setStage(data.stage);
      if (data.error) { setError(data.error); setStage(""); }
      if (data.found) {
        const fresh = data.found;
        setFound((old) => old ? old.map((f, i) => ({ ...f, readings: { ...f.readings, ...fresh[i].readings } })) : fresh);
        if (data.reader === "released") setStage("");
      }
    };
    current.onerror = () => {
      current.terminate();
      worker.current = undefined;
      setError("The models stopped unexpectedly. Try again, or try a smaller image.");
      setStage("");
    };
    const image = target.pixels.getContext("2d")!.getImageData(0, 0, target.width, target.height);
    current.postMessage({ turn: mine, image, reader: "tuned" }, [image.data.buffer]);
    current.postMessage({ turn: mine, reader: "released" });
  };

  useEffect(() => {
    openSample(SAMPLES[0].file);
    setLog(loadLog());
    return () => worker.current?.terminate();
  }, []);

  const upload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const mine = turn.current += 1;
    try {
      const next = await openPage(file, file.name);
      if (turn.current !== mine) return;
      start(next);
      run(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  // Every slider move reruns the threshold, the overlap rule and the joining rules on what the models already said.
  const chain = (name: ReaderName) => {
    if (!found?.every((f) => f.readings[name])) return undefined;
    const start = performance.now();
    const settled = settle(found.map((f): Region => ({ id: f.id, polygon: f.polygon, score: f.score, ...f.readings[name]! })), confidence, overlap);
    performance.measure(`join ${name}`, { start });
    return settled;
  };
  const tuned = useMemo(() => chain("tuned"), [found, confidence, overlap]);
  const released = useMemo(() => chain("released"), [found, confidence, overlap]);
  const results: Record<Shown, PagePrediction | undefined> = { tuned, released, baseline: saved };
  const result = results[shown], rival = results[mine ? other : "tuned"];
  const { regions, missing } = useMemo(() => result ? compare(result, rival) : { regions: [], missing: [] }, [result, rival]);
  const decisions = (shown === "tuned" ? tuned : shown === "released" ? released : undefined)?.decisions ?? [];

  const key = (r: Region) => `${shown}/${r.id}`;
  const textOf = (r: Region) => edits[key(r)] ?? r.text;
  const words = result ? toWords(result) : [];
  const corrected = (w: Word) => w.regions.map(textOf).join("");
  const word = words.find((w) => w.regions.some((r) => r.id === traced));
  const lit = new Set(word?.regions.map((r) => r.id));
  const count = (s: Status) => regions.filter((r) => r.status === s).length;

  const show = (id: string) => {
    setTraced(id);
    requestAnimationFrame(() => trace.current?.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }));
  };

  const correct = (region: Region, text: string) => {
    const read = textOf(region);
    if (!page || text === read) return;
    const next = [...log, { time: new Date().toISOString(), page: page.name, reader: NAMES[shown], region: region.id, polygon: region.polygon, read, corrected: text }];
    setEdits((e) => ({ ...e, [key(region)]: text }));
    setLog(next);
    setError(saveLog(next) ? "" : "Your browser would not store that correction. Download the list to keep it.");
  };

  const download = () => {
    const url = URL.createObjectURL(new Blob(log.map((c) => JSON.stringify(c) + "\n"), { type: "application/jsonl" }));
    Object.assign(document.createElement("a"), { href: url, download: "corrections.jsonl" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <main>
      <header className="hero">
        <FocusLines x={930} y={200} />
        <div>
          <h1>Manga <span>sound-effect</span> reader</h1>
          <p>Finds the hand-drawn sound effects on a manga page, reads them, and joins the pieces of split words. Click any word to see how it got there.</p>
        </div>
        <p className="effect"><b lang="ja">プルルル</b> <span>“purururu”, a phone ringing</span></p>
      </header>

      <div className="controls">
        {UPLOADS && (
          <label className="button primary">
            Upload a page
            <input type="file" accept="image/*" onChange={upload} />
          </label>
        )}
        <div className="samples" role="group" aria-label="Sample pages">
          {SAMPLES.map((s) => (
            <button key={s.file} aria-pressed={page?.name === s.file} onClick={() => openSample(s.file)}>{s.label}</button>
          ))}
        </div>
        <p className="note">{UPLOADS
          ? "Your page stays on your device. The models run in your browser, and the first upload downloads 324 MB of them."
          : "The models ran on these two pages beforehand. The thresholds, joining rules and comparisons run live as you change them. You can't upload your own page here, because the models were trained on Manga109 images and are not published."}</p>
      </div>
      {error && <p role="alert">{error}</p>}

      <div className="reader">
        <figure className="sheet">
          {page && (
            <svg viewBox={`0 0 ${page.width} ${page.height}`} role="group" aria-label="Manga page with its sound effects outlined">
              <image href={page.url} width={page.width} height={page.height} />
              {missing.map((r) => <polygon key={`m${r.id}`} className="region missing" points={r.polygon.join(" ")}><title>{`Missed here. The other found: ${r.text}`}</title></polygon>)}
              {regions.map(({ region: r, status }) => (
                <polygon key={r.id} className={`region ${status}${hovered === r.id || lit.has(r.id) ? " active" : ""}`} points={r.polygon.join(" ")}
                  onMouseEnter={() => setHovered(r.id)} onMouseLeave={() => setHovered(undefined)} onClick={() => show(r.id)} role="img" aria-label={textOf(r)} />
              ))}
              {words.filter((w) => w.regions.length > 1).map((w) => <polyline key={w.key} className="join" points={w.regions.map(centre).join(" ")} />)}
              {regions.filter(({ region: r }) => hovered === r.id || lit.has(r.id)).map(({ region: r }) => <Tag key={`t${r.id}`} region={r} text={textOf(r)} page={page} />)}
            </svg>
          )}
          {page?.name === "blackjack-vol1-p39.jpg" && (
            <figcaption>『ブラックジャックによろしく』 佐藤秀峰 · Give My Regards to Black Jack, SHUHO SATO, volume 1. <a href="https://densho810.com/free/">Free to reuse</a></figcaption>
          )}
          {page?.name === "drawn.png" && <figcaption>Drawn for this project by code, stroke by stroke and with no font. It says ドンッ, ザー, ガタッ and ピカッ.</figcaption>}
        </figure>

        <div className="side">
          <section className="panel">
          {sample && (
            <Choice name="against" legend="Compare the fine-tuned reader with" value={against} onChange={(v) => { setAgainst(v); setTraced(undefined); }}
              options={[{ id: "baseline", label: "COO authors, precomputed" }, { id: "released", label: "manga-ocr as released" }]} />
          )}
          <Choice name="shown" legend="Show" value={mine ? "tuned" : other} onChange={(v) => { setMine(v === "tuned"); setTraced(undefined); }}
            options={[{ id: "tuned", label: NAMES.tuned }, { id: other, label: NAMES[other] }]} />
          <p>{ABOUT[shown]}</p>
          <p className="status" aria-live="polite">{stage && `${stage}…`}</p>
          </section>

          {found && (
            <fieldset className="sliders panel" disabled={shown === "baseline"}>
              <legend className="sr">Thresholds</legend>
              <label>Detection confidence, at least <output>{Math.round(confidence * 100)}%</output>
                <input type="range" min={FLOOR} max={0.95} step={0.01} value={confidence} style={filled((confidence - FLOOR) / (0.95 - FLOOR))} onChange={(e) => setConfidence(Number(e.target.value))} /></label>
              <label>Overlap allowed <output>{overlap >= 1 ? "any" : `${Math.round(overlap * 100)}%`}</output>
                <input type="range" min={0} max={1} step={0.01} value={overlap} style={filled(overlap)} onChange={(e) => setOverlap(Number(e.target.value))} /></label>
              <p>{shown === "baseline" ? "The precomputed results were saved at one setting, so the sliders don't move them."
                : "If two regions overlap by more than this share of the smaller, the less certain one goes. At the usual confidence they rarely do."}</p>
              {(confidence !== CONFIDENCE || overlap !== OVERLAP) && shown !== "baseline" &&
                <button className="link" onClick={() => { setConfidence(CONFIDENCE); setOverlap(OVERLAP); }}>Back to the settings used for the published numbers</button>}
            </fieldset>
          )}

          {result && (
            <section className="panel">
              <p className="totals" aria-live="polite"><b>{result.regions.length}</b> {result.regions.length === 1 ? "region" : "regions"} <b>{words.length}</b> {words.length === 1 ? "word" : "words"}</p>
              <div ref={trace}>
                {word && page && <Trace word={word} image={page.pixels} page={page} shown={shown} confidence={confidence} decisions={decisions} onClose={() => setTraced(undefined)} />}
              </div>
              {rival && regions.length + missing.length > 0 && (
                <div className="shares" aria-hidden="true">
                  {(Object.keys(STATUS) as Status[]).map((s) => count(s) > 0 && <i key={s} className={s} style={{ flexGrow: count(s) }} />)}
                  {missing.length > 0 && <i className="missing" style={{ flexGrow: missing.length }} />}
                </div>
              )}
              {rival && (
                <ul className="key" aria-label="What the colours mean">
                  {(Object.keys(STATUS) as Status[]).map((s) => <li key={s}><i className={s} />{STATUS[s]}<b>{count(s)}</b></li>)}
                  <li><i className="missing" />Only the other found it<b>{missing.length}</b></li>
                </ul>
              )}
              <h2>Readings</h2>
              {regions.length ? (
                <ol className="readings">
                  {regions.map((c) => (
                    <Line key={`${key(c.region)}/${c.region.polygon[0]}`} compared={c} text={textOf(c.region)} differs={!!rival}
                      active={hovered === c.region.id || lit.has(c.region.id)} onHover={(on) => setHovered(on ? c.region.id : undefined)}
                      onTrace={() => show(c.region.id)} onSave={(t) => correct(c.region, t)} />
                  ))}
                </ol>
              ) : <p>No sound effects found at these settings.</p>}
              {words.some((w) => w.regions.length > 1) && (
                <>
                  <h2>Joined words</h2>
                  <ul className="joined">
                    {words.filter((w) => w.regions.length > 1).map((w) => <li key={w.key}><b lang="ja">{corrected(w)}</b> <span lang="ja">{w.regions.map(textOf).join(" + ")}</span></li>)}
                  </ul>
                </>
              )}
            </section>
          )}
        </div>
      </div>

      <section className="log panel" aria-labelledby="log">
        <h2 id="log">Your corrections</h2>
        {log.length ? (
          <>
            <table>
              <thead><tr><th>Read as</th><th>Corrected to</th><th>Reader</th><th>Page</th></tr></thead>
              <tbody>
                {log.slice(-8).reverse().map((c, i) => (
                  <tr key={`${c.time}${i}`}><td lang="ja">{c.read || "nothing"}</td><td lang="ja">{c.corrected || "nothing"}</td><td>{c.reader}</td><td>{c.page}</td></tr>
                ))}
              </tbody>
            </table>
            <p>{log.length > 8 ? `The latest 8 of ${log.length}. ` : ""}<button className="link" onClick={download}>Download them all as JSON lines</button></p>
          </>
        ) : <p>None yet. The ones you save are kept in this browser and sent nowhere.</p>}
      </section>
    </main>
  );
}

/** How full a slider's track is drawn. */
const filled = (share: number) => ({ "--filled": `${share * 100}%` }) as CSSProperties;

/** What a region says, lettered beside it on the page. */
function Tag({ region, text, page }: { region: Region; text: string; page: { width: number; height: number } }) {
  const size = page.width / 26, letters = [...(text || "nothing")];
  const wide = letters.reduce((sum, c) => sum + (c.charCodeAt(0) < 256 ? 0.62 : 1), 0) * size + size;
  const xs = region.polygon.map((p) => p[0]), top = Math.min(...region.polygon.map((p) => p[1]));
  const middle = (Math.min(...xs) + Math.max(...xs)) / 2;
  const x = Math.max(0, Math.min(middle - wide / 2, page.width - wide)), y = Math.max(0, top - size * 1.9);
  return (
    <g className="tag" aria-hidden="true">
      <rect x={x} y={y} width={wide} height={size * 1.7} />
      <text x={x + wide / 2} y={y + size * 1.22} fontSize={size} textAnchor="middle" lang="ja">{letters.join("")}</text>
    </g>
  );
}

function Choice<T extends string>({ name, legend, value, options, onChange }: {
  name: string; legend: string; value: T; options: { id: T; label: string }[]; onChange: (id: T) => void;
}) {
  return (
    <fieldset className="toggle">
      <legend>{legend}</legend>
      {options.map((o) => (
        <label key={o.id}>
          <input type="radio" name={name} checked={value === o.id} onChange={() => onChange(o.id)} />
          <span>{o.label}</span>
        </label>
      ))}
    </fieldset>
  );
}

function Line({ compared: { region, status, other }, text, active, differs, onHover, onTrace, onSave }: {
  compared: Compared; text: string; active: boolean; differs: boolean; onHover: (on: boolean) => void; onTrace: () => void; onSave: (text: string) => void;
}) {
  const [draft, setDraft] = useState(text);
  const submit = (e: FormEvent) => { e.preventDefault(); setDraft(draft.trim()); onSave(draft.trim()); };
  return (
    <li className={active ? "active" : ""} onMouseEnter={() => onHover(true)} onMouseLeave={() => onHover(false)}>
      <form onSubmit={submit}>
        <i className={differs ? status : "same"} />
        <input lang="ja" value={draft} maxLength={200} aria-label={`Reading ${Number(region.id) + 1}`}
          onChange={(e) => setDraft(e.target.value)} onFocus={() => onHover(true)} onBlur={() => onHover(false)} autoComplete="off" spellCheck={false} />
        {draft.trim() !== text ? <button className="button">Save</button> : <button type="button" className="button" onClick={onTrace}>Trace</button>}
      </form>
      {status === "reads" && <small>The other reads <span lang="ja">{other || "nothing"}</span></small>}
      {text !== region.text && <small>Corrected from <span lang="ja">{region.text || "nothing"}</span></small>}
    </li>
  );
}
