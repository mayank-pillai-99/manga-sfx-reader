"use client";

import { type ChangeEvent, type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { compare, type Compared, type Status } from "./lib/compare";
import type { Correction } from "./lib/corrections";
import { centre, type PagePrediction, type Region, toWords } from "./lib/predictions";

type Model = "baseline" | "mine";
type Page = { name: string; url: string; width: number; height: number; image: Blob };
type Run = { result?: PagePrediction; stage?: string; error?: string };

const SAMPLES = [
  { file: "blackjack-vol1-p39.jpg", label: "Manga page" },
  { file: "drawn.png", label: "Unfamiliar lettering" },
];
const MODELS: { id: Model; label: string; about: string }[] = [
  { id: "baseline", label: "Baseline", about: "The COO authors' models: DBNet++, their reader and their linker. Gets 60.05 on the benchmark's 949 test pages." },
  { id: "mine", label: "Mine", about: "This project's detector, fine-tuned manga-ocr and linking rules. Gets 58.15 on the same pages, 1.90 below the baseline, because its detector misses more." },
];
const STATUS: Record<Status, string> = { same: "Same in both", reads: "Read differently", only: "Only this one found it" };
const EMPTY: Record<Model, Run> = { baseline: {}, mine: {} };
const MAX_HEIGHT = 3000;

/** Redraw the page upright, at a sensible size, so both models and the screen see the same pixels. */
async function openPage(file: Blob, name: string): Promise<Page> {
  const bitmap = await createImageBitmap(file).catch(() => { throw new Error(`${name} could not be opened as an image.`); });
  const scale = Math.min(1, MAX_HEIGHT / bitmap.height);
  const canvas = new OffscreenCanvas(Math.max(Math.round(bitmap.width * scale), 1), Math.max(Math.round(bitmap.height * scale), 1));
  const context = canvas.getContext("2d")!;
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const image = await canvas.convertToBlob({ type: "image/png" });
  return { name, url: URL.createObjectURL(image), width: canvas.width, height: canvas.height, image };
}

async function pixels(page: Page) {
  const bitmap = await createImageBitmap(page.image);
  const context = new OffscreenCanvas(page.width, page.height).getContext("2d")!;
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(0, 0, page.width, page.height);
}

export default function Home() {
  const [page, setPage] = useState<Page>();
  const [runs, setRuns] = useState(EMPTY);
  const [model, setModel] = useState<Model>("mine");
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [log, setLog] = useState<Correction[]>([]);
  const [active, setActive] = useState<string>();
  const [error, setError] = useState("");
  const worker = useRef<Worker>(undefined);
  const turn = useRef(0);

  const start = (next: Page, saved?: Record<Model, PagePrediction>) => {
    turn.current += 1;
    setPage((old) => { if (old) URL.revokeObjectURL(old.url); return next; });
    setEdits({});
    setActive(undefined);
    setError("");
    if (saved) setRuns({ baseline: { result: saved.baseline }, mine: { result: saved.mine } });
    else run(next);
  };

  const openSample = async (file: string) => {
    const mine = turn.current += 1;
    try {
      const [image, saved] = await Promise.all([
        fetch(`/samples/${file}`).then((r) => r.blob()),
        fetch(`/samples/${file.replace(/\.\w+$/, "")}.json`).then((r) => r.json()),
      ]);
      const next = await openPage(image, file);
      if (turn.current === mine) start(next, saved);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const run = async (target: Page) => {
    const mine = turn.current += 1; // a later page or run makes this one's answers stale
    const update = (id: Model, value: Run) => { if (turn.current === mine) setRuns((r) => ({ ...r, [id]: value })); };
    setRuns({ baseline: { stage: "Running on this machine's server" }, mine: { stage: "Starting" } });
    setEdits({});
    fetch("/api/baseline", { method: "POST", body: target.image })
      .then(async (r) => { const body = await r.json(); update("baseline", r.ok ? { result: body } : { error: body.error }); })
      .catch(() => update("baseline", { error: "The app's server did not answer." }));
    worker.current ??= new Worker(new URL("./lib/reader.worker.ts", import.meta.url), { type: "module" });
    worker.current.onmessage = ({ data }: MessageEvent<Run>) => update("mine", data);
    worker.current.onerror = () => {
      update("mine", { error: "My models stopped unexpectedly. Try again, or try a smaller image." });
      worker.current?.terminate();
      worker.current = undefined;
    };
    const image = await pixels(target);
    worker.current?.postMessage(image, [image.data.buffer]);
  };

  useEffect(() => {
    openSample(SAMPLES[0].file);
    fetch("/api/corrections").then((r) => r.json()).then(setLog).catch(() => {});
    return () => worker.current?.terminate();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const upload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      start(await openPage(file, file.name));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const shown = runs[model];
  const other = runs[model === "mine" ? "baseline" : "mine"];
  const { regions, missing } = useMemo(
    () => shown.result ? compare(shown.result, other.result) : { regions: [], missing: [] }, [shown.result, other.result]);
  const key = (r: Region) => `${model}/${r.id}`;
  const textOf = (r: Region) => edits[key(r)] ?? r.text;
  const joined = shown.result ? toWords({ ...shown.result, regions: shown.result.regions.map((r) => ({ ...r, text: textOf(r) })) }).filter((w) => w.regions.length > 1) : [];
  const count = (s: Status) => regions.filter((r) => r.status === s).length;

  const correct = async (region: Region, corrected: string) => {
    const read = textOf(region);
    if (!page || corrected === read) return;
    const entry: Correction = { time: new Date().toISOString(), page: page.name, model, region: region.id, polygon: region.polygon, read, corrected };
    setEdits((e) => ({ ...e, [key(region)]: corrected }));
    setLog((l) => [...l, entry]);
    const reply = await fetch("/api/corrections", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(entry) }).catch(() => undefined);
    setError(reply?.ok ? "" : "That correction is in the list below but could not be saved to the log file. Download the list to keep it.");
  };

  const download = () => {
    const url = URL.createObjectURL(new Blob(log.map((c) => JSON.stringify(c) + "\n"), { type: "application/jsonl" }));
    Object.assign(document.createElement("a"), { href: url, download: "corrections.jsonl" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <main>
      <header>
        <h1>Manga sound-effect reader</h1>
        <p>Finds the hand-drawn sound effects on a manga page, reads them, and joins the pieces of split words. It makes mistakes: fix any reading in the list.</p>
        <div className="controls">
          <label className="button primary">
            Upload a page
            <input type="file" accept="image/*" onChange={upload} />
          </label>
          <span>or try</span>
          {SAMPLES.map((s) => (
            <button key={s.file} className="button" aria-pressed={page?.name === s.file} onClick={() => openSample(s.file)}>{s.label}</button>
          ))}
          {page && SAMPLES.some((s) => s.file === page.name) && (
            <button className="link" onClick={() => run(page)} disabled={!!runs.mine.stage || !!runs.baseline.stage}>Run the models again here</button>
          )}
        </div>
        {error && <p role="alert">{error}</p>}
      </header>

      <div className="reader">
        <figure className="sheet">
          {page && (
            <svg viewBox={`0 0 ${page.width} ${page.height}`} role="img" aria-label="Manga page with its sound effects outlined">
              <image href={page.url} width={page.width} height={page.height} />
              {missing.map((r) => <polygon key={`m${r.id}`} className="region missing" points={r.polygon.join(" ")}><title>{`Missed here. The other found: ${r.text}`}</title></polygon>)}
              {regions.map(({ region: r, status }) => (
                <polygon key={r.id} className={`region ${status}${active === r.id ? " active" : ""}`} points={r.polygon.join(" ")}
                  onMouseEnter={() => setActive(r.id)} onMouseLeave={() => setActive(undefined)}
                  onClick={() => document.getElementById(`read-${r.id}`)?.focus()}><title>{textOf(r)}</title></polygon>
              ))}
              {joined.map((w) => <polyline key={w.key} className="join" points={w.regions.map(centre).join(" ")} />)}
            </svg>
          )}
          {page?.name === "blackjack-vol1-p39.jpg" && (
            <figcaption>『ブラックジャックによろしく』 佐藤秀峰 · Give My Regards to Black Jack, SHUHO SATO, volume 1. <a href="https://densho810.com/free/">Free to reuse</a></figcaption>
          )}
          {page?.name === "drawn.png" && <figcaption>Drawn for this project by code, stroke by stroke and with no font. It says ドンッ, ザー, ガタッ and ピカッ.</figcaption>}
        </figure>

        <div className="side">
          <fieldset className="toggle">
            <legend>Show the readings of</legend>
            {MODELS.map((m) => (
              <label key={m.id}>
                <input type="radio" name="model" checked={model === m.id} onChange={() => { setModel(m.id); setActive(undefined); }} />
                <span>{m.label}</span>
              </label>
            ))}
          </fieldset>
          <p>{MODELS.find((m) => m.id === model)!.about}</p>

          <div aria-live="polite">
            {shown.stage && <p className="status">{shown.stage}…</p>}
            {shown.error && <p role="alert">{shown.error}</p>}
          </div>

          {shown.result && (
            <>
              {other.result ? (
                <ul className="key" aria-label="What the colours mean">
                  {(Object.keys(STATUS) as Status[]).map((s) => <li key={s}><i className={s} />{STATUS[s]}<b>{count(s)}</b></li>)}
                  <li><i className="missing" />Only the other found it<b>{missing.length}</b></li>
                </ul>
              ) : <p className="status">{other.error ?? "Waiting for the other model before colouring the differences."}</p>}

              <h2>Readings</h2>
              {regions.length ? (
                <ol className="readings">
                  {regions.map((c) => (
                    <Reading key={`${key(c.region)}/${c.region.polygon[0]}/${c.region.text}`} compared={c} text={textOf(c.region)} active={active === c.region.id} differs={!!other.result}
                      onHover={(on) => setActive(on ? c.region.id : undefined)} onSave={(t) => correct(c.region, t)} />
                  ))}
                </ol>
              ) : <p>No sound effects found on this page.</p>}
              {joined.length > 0 && (
                <>
                  <h2>Joined words</h2>
                  <ul className="joined">
                    {joined.map((w) => <li key={w.key}><b lang="ja">{w.text}</b> <span lang="ja">{w.regions.map((r) => r.text).join(" + ")}</span></li>)}
                  </ul>
                </>
              )}
            </>
          )}
        </div>
      </div>

      <section className="log" aria-labelledby="log">
        <h2 id="log">Corrections</h2>
        {log.length ? (
          <>
            <table>
              <thead><tr><th>Read as</th><th>Corrected to</th><th>Model</th><th>Page</th></tr></thead>
              <tbody>
                {log.slice(-8).reverse().map((c, i) => (
                  <tr key={`${c.time}${i}`}><td lang="ja">{c.read || "nothing"}</td><td lang="ja">{c.corrected || "nothing"}</td><td>{c.model === "mine" ? "Mine" : "Baseline"}</td><td>{c.page}</td></tr>
                ))}
              </tbody>
            </table>
            <p>{log.length > 8 ? `The latest 8 of ${log.length}. ` : ""}<button className="link" onClick={download}>Download them all as JSON lines</button></p>
          </>
        ) : <p>None yet. Each one you save is added to data/corrections.jsonl on this machine.</p>}
      </section>
    </main>
  );
}

function Reading({ compared: { region, status, other }, text, active, differs, onHover, onSave }: {
  compared: Compared; text: string; active: boolean; differs: boolean; onHover: (on: boolean) => void; onSave: (text: string) => void;
}) {
  const [draft, setDraft] = useState(text);
  const changed = draft.trim() !== text;
  const submit = (e: FormEvent) => { e.preventDefault(); setDraft(draft.trim()); onSave(draft.trim()); };
  return (
    <li className={active ? "active" : ""} onMouseEnter={() => onHover(true)} onMouseLeave={() => onHover(false)}>
      <form onSubmit={submit}>
        <i className={differs ? status : "same"} />
        <input id={`read-${region.id}`} lang="ja" value={draft} maxLength={200} aria-label={`Reading ${Number(region.id) + 1}`}
          onChange={(e) => setDraft(e.target.value)} onFocus={() => onHover(true)} onBlur={() => onHover(false)} autoComplete="off" spellCheck={false} />
        <button className="button" disabled={!changed}>Save</button>
      </form>
      {status === "reads" && <small>The other model reads <span lang="ja">{other || "nothing"}</span></small>}
      {text !== region.text && <small>Corrected from <span lang="ja">{region.text || "nothing"}</span></small>}
    </li>
  );
}
