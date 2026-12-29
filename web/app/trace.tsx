"use client";

import { useEffect, useRef } from "react";
import { area, grow } from "./lib/geometry";
import type { Point, Region, Word } from "./lib/predictions";
import type { Decision } from "./lib/rules";

export type Shown = "tuned" | "released" | "baseline";

/** How one word got here: the region found, what the reader saw and said, and the joining decision. */
export function Trace({ word, image, page, shown, confidence, decisions, onClose }: {
  word: Word; image: OffscreenCanvas; page: { width: number; height: number }; shown: Shown;
  confidence: number; decisions: Decision[]; onClose: () => void;
}) {
  const ids = new Set(word.regions.map((r) => r.id));
  const about = decisions.filter((d) => ids.has(d.first.id) || ids.has(d.second.id));
  const joined = about.filter((d) => d.ok), refused = about.filter((d) => !d.ok);
  const saved = shown === "baseline";
  return (
    <section className="trace" aria-labelledby="trace">
      <h2 id="trace">How <span lang="ja">{word.text || "this empty reading"}</span> got here</h2>
      <button className="link" onClick={onClose}>Close</button>
      <ol>
        <li>
          <h3>Found</h3>
          {word.regions.map((r) => (
            <div className="step" key={r.id}>
              <Crop image={image} region={r} page={page} />
              <p>The detector is <b>{percent(r.score)}</b> sure this is a sound effect. {saved ? "The authors' settings keep it." : `The threshold is ${percent(confidence)}.`}</p>
            </div>
          ))}
        </li>
        <li>
          <h3>Read</h3>
          {word.regions.map((r) => (
            <div className="step" key={r.id}>
              <Crop image={image} region={r} page={page} asReader />
              {r.sure ? (
                <ul className="letters" aria-label="How sure the reader is of each character">
                  {[...r.text].map((c, i) => <li key={i}><b lang="ja">{c}</b>{r.sure![i] !== undefined && <span>{percent(r.sure![i])}</span>}</li>)}
                  {!r.text && <li>Nothing</li>}
                </ul>
              ) : <p><b lang="ja">{r.text || "Nothing"}</b><br />The authors' reader crops and turns regions its own way. Only its answer was saved.</p>}
            </div>
          ))}
        </li>
        <li>
          <h3>Joined?</h3>
          {saved ? (
            <p>{word.regions.length > 1 ? "Yes. " : "No. "}The authors' trained linker decided this. It gives no reason.</p>
          ) : (
            <>
              {joined.map((d) => <p key={`${d.first.id}+${d.second.id}`}><b>Yes,</b> <span lang="ja">{d.first.text} + {d.second.text}</span>: {d.why}.</p>)}
              {!joined.length && <p><b>No,</b> it stands alone.{!refused.length && " Nothing else is near enough to consider."}</p>}
              {refused.slice(0, 3).map((d) => <p key={`${d.first.id}-${d.second.id}`}>Not <span lang="ja">{d.first.text || "?"} + {d.second.text || "?"}</span>: {d.why}.</p>)}
              {refused.length > 3 && <p>{refused.length - 3} more pairs were refused.</p>}
            </>
          )}
        </li>
      </ol>
    </section>
  );
}

const percent = (v: number) => `${Math.floor(v * 100)}%`;

/** The region cut out of the page. `asReader` squashes it to a square and fades its surroundings, as crop() in the worker does. */
function Crop({ image, region, page, asReader }: { image: OffscreenCanvas; region: Region; page: { width: number; height: number }; asReader?: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const scale = page.height / 1170; // the reader works on a page this many pixels high
    const pad = 0.06 * Math.sqrt(area(region.polygon)) + scale;
    const xs = region.polygon.map((p) => p[0]), ys = region.polygon.map((p) => p[1]);
    const x = Math.max(Math.min(...xs) - pad, 0), y = Math.max(Math.min(...ys) - pad, 0);
    const w = Math.min(Math.max(...xs) + pad, page.width) - x, h = Math.min(Math.max(...ys) + pad, page.height) - y;
    const size = 224, by = asReader ? [size / w, size / h] : [size / Math.max(w, h), size / Math.max(w, h)];
    const target = canvas.current!, context = target.getContext("2d")!;
    [target.width, target.height] = [Math.max(w * by[0], 1), Math.max(h * by[1], 1)];
    context.drawImage(image, x, y, w, h, 0, 0, target.width, target.height);
    const draw = (points: Point[]) => points.forEach(([px, py], i) => context[i ? "lineTo" : "moveTo"]((px - x) * by[0], (py - y) * by[1]));
    context.beginPath();
    if (asReader) {
      context.rect(0, 0, target.width, target.height);
      for (const ring of grow(region.polygon, pad)) { draw(ring); context.closePath(); }
      context.fillStyle = "rgb(255 255 255 / 75%)";
      context.fill("evenodd");
    } else {
      draw(region.polygon);
      context.closePath();
      context.lineWidth = 4;
      context.strokeStyle = getComputedStyle(target).color;
      context.stroke();
    }
  }, [image, region, page, asReader]);
  return <canvas ref={canvas} role="img" aria-label={asReader ? "What the reader was given" : "The region found on the page"} />;
}
