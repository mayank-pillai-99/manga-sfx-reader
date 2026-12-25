"use client";

import { type ChangeEvent, useEffect, useState } from "react";
import { centre, parsePredictions, type Predictions, toWords } from "./predictions";

type Page = { url: string; width: number; height: number };

async function readImage(file: File): Promise<Page> {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
  } catch {
    URL.revokeObjectURL(url);
    throw new Error(`${file.name} could not be opened as an image.`);
  }
  return { url, width: img.naturalWidth, height: img.naturalHeight };
}

export default function Home() {
  const [page, setPage] = useState<Page>();
  const [predictions, setPredictions] = useState<Predictions>();
  const [pageKey, setPageKey] = useState("");
  const [active, setActive] = useState<string>();
  const [error, setError] = useState("");

  useEffect(() => () => { if (page) URL.revokeObjectURL(page.url); }, [page]);

  const pick = (load: (file: File) => Promise<void>) => async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      await load(file);
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const words = predictions?.[pageKey] ? toWords(predictions[pageKey]) : [];

  return (
    <main>
      <header>
        <h1>Manga sound-effect reader</h1>
        <p>No model is connected yet. This page draws a predictions file over a manga page. Both files stay in your browser.</p>
        <div className="controls">
          <label className="button">
            Choose page image
            <input type="file" accept="image/*" onChange={pick(async (f) => setPage(await readImage(f)))} />
          </label>
          <label className="button">
            Choose predictions file
            <input type="file" accept="application/json,.json" onChange={pick(async (f) => {
              const parsed = parsePredictions(await f.text());
              setPredictions(parsed);
              setPageKey(Object.keys(parsed)[0]);
            })} />
          </label>
          {predictions && (
            <label>
              Page{" "}
              <select value={pageKey} onChange={(e) => setPageKey(e.target.value)}>
                {Object.keys(predictions).map((k) => <option key={k}>{k}</option>)}
              </select>
            </label>
          )}
        </div>
        {error && <p role="alert">{error}</p>}
      </header>

      <div className="reader">
        <div className="sheet">
          {page ? (
            <svg viewBox={`0 0 ${page.width} ${page.height}`} role="img" aria-label="Manga page with sound-effect regions">
              <image href={page.url} width={page.width} height={page.height} />
              {words.map((w) => (
                <g key={w.key} className={w.key === active ? "word active" : "word"}
                  onMouseEnter={() => setActive(w.key)} onMouseLeave={() => setActive(undefined)}>
                  {w.regions.map((r) => <polygon key={r.id} points={r.polygon.join(" ")} />)}
                  {w.regions.length > 1 && <polyline points={w.regions.map(centre).join(" ")} />}
                </g>
              ))}
            </svg>
          ) : <p className="empty">Choose a page image to start.</p>}
        </div>

        <section aria-labelledby="words">
          <h2 id="words">Words</h2>
          {words.length ? (
            <ul>
              {words.map((w) => (
                <li key={w.key} className={w.key === active ? "active" : ""}
                  onMouseEnter={() => setActive(w.key)} onMouseLeave={() => setActive(undefined)}>
                  <span lang="ja">{w.text}</span>
                  {w.regions.length > 1 && <small>joined from <span lang="ja">{w.regions.map((r) => r.text).join(" + ")}</span></small>}
                </li>
              ))}
            </ul>
          ) : <p>{predictions ? "This page has no sound effects in the predictions file." : "Choose a predictions file to list its words."}</p>}
        </section>
      </div>
    </main>
  );
}
