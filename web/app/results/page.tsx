import type { Metadata } from "next";
import { FocusLines } from "../focus";
import data from "./data.json";

export const metadata: Metadata = { title: "Results · Manga sound-effect reader" };

type Range = number[];
const n2 = (v: number) => v.toFixed(2);
const signed = (v: number, digits = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}`;
const share = (a: number, b: number) => `${Math.round(100 * a / b)}%`;
const seconds = (v: number) => `${v < 1 ? v.toFixed(2) : v.toFixed(1)} s`;
const count = (v: number) => v.toLocaleString("en-US");

const SECTIONS = [["chain", "The whole chain"], ["stages", "Each stage alone"], ["worth", "What a point is worth"], ["losses", "Where words are lost"], ["time", "Time per page"], ["check", "Check it yourself"]];

type Gain = { points: number; "95%": Range };

/** The finding as two pairs of bars on one scale: what each better part gains alone, and what is left of it in the chain. */
function Gains({ rows }: { rows: { name: string; on: string; alone: Gain; chained: Gain }[] }) {
  const most = Math.max(...rows.flatMap((r) => [r.alone.points, r.chained.points]));
  return (
    <figure className="gains">
      <figcaption>Points gained <span><i className="alone" />on its own</span> <span><i className="chained" />in the whole chain</span></figcaption>
      {rows.map((r) => (
        <div key={r.name}>
          <h2>{r.name} <small>on {r.on}</small></h2>
          {([["alone", r.alone], ["chained", r.chained]] as const).map(([kind, g]) => (
            <p key={kind}>
              <span className="sr">{kind === "alone" ? "On its own" : "In the whole chain"}: </span>
              <i className={kind} style={{ width: `${(100 * g.points) / most}%` }} />
              <b>{n2(g.points)}</b><Between range={g["95%"]} />
            </p>
          ))}
        </div>
      ))}
    </figure>
  );
}

function Between({ range, sign }: { range: Range; sign?: boolean }) {
  const [a, b] = range.map((v) => (sign ? signed(v) : n2(v)));
  return <small className="range">{a} to {b}</small>;
}

export default function Results() {
  const { finding, stages, chains, slopes, errors, dropped, unfamiliar, latency } = data;
  const stage = Object.entries(errors.stages);
  const right = (texts: string[]) => texts.filter((t, i) => t === unfamiliar.drawn[i]).length;
  const slope = [["Detection", slopes.detection], ["Reading", slopes.reading], ["Linking", slopes.linking]] as const;
  return (
    <main className="results">
      <header className="hero">
        <FocusLines x={600} y={200} />
        <div>
          <h1>A better reader helped. A much better linker barely did.</h1>
          <p>
            On manga volumes its base model had never seen, my fine-tuned reader adds <b>{n2(finding.reader_end_to_end.points)} points</b> to the whole chain.
            The authors' trained linker beats simple rules by {Math.abs(stages[2].gain.value).toFixed(0)} points on its own, but adds
            only <b>{n2(finding.linker_end_to_end.points)}</b>, because only {data.links} links exist among {count(data.words)} words.
          </p>
        </div>
        <Gains rows={[
          { name: "Better reader", on: "the 4 test volumes its base model never saw", alone: finding.reader_alone, chained: finding.reader_end_to_end },
          { name: "Better linker", on: "all 10 test volumes", alone: { points: -stages[2].gain.value, "95%": stages[2].gain["95%"].map((v) => -v).reverse() }, chained: finding.linker_end_to_end },
        ]} />
      </header>

      <aside aria-label="On this page">
        <ol>{SECTIONS.map(([id, label]) => <li key={id}><a href={`#${id}`}>{label}</a></li>)}</ol>
      </aside>

      <article>
      <p>
        Everything is measured on the {data.pages} test pages of <a href="https://github.com/ku21fan/COO-Comic-Onomatopoeia">COO</a>, a benchmark of manga sound effects.
        The ranges are 95% intervals from resampling pages. The paper scores each stage with perfect input from the others. Here the stages are chained, so errors add up.
      </p>

      <h2 id="chain">The whole chain</h2>
      <p>A word counts only if every piece is found, read exactly and joined correctly.</p>
      <Table head={["Chain", "Detector", "Reader", "Linker", "Detection", "Reading", "End to end", "Against baseline", "Words right"]} numbers={4}
        rows={chains.map((c) => [<b key="n">{c.name}</b>, c.detector, c.reader, c.linker, n2(c.detection), n2(c.reading),
          <span key="e"><b>{n2(c.end_to_end)}</b><Between range={c["95%"]} /></span>,
          c.gain ? <span key="g">{signed(c.gain.gain)}<Between range={c.gain["95%"]} sign /></span> : "", count(c.right)])} />
      <p>
        My reader is an improvement. My detector is not, and with all three of my parts the chain falls below the baseline.
        “Reading” here covers only the regions each detector found, so it changes with the detector.
      </p>

      <h2 id="stages">Each stage alone</h2>
      <Table head={["Stage", "Measured by", "Authors'", "Mine", "Difference"]} numbers={2}
        rows={stages.map((s) => [<b key="s">{s.stage}</b>, s.metric, <span key="a">{n2(s.authors.value)}<Between range={s.authors["95%"]} /></span>,
          <span key="m">{n2(s.mine.value)}<Between range={s.mine["95%"]} /></span>, <span key="g"><b>{signed(s.gain.value)}</b><Between range={s.gain["95%"]} sign /></span>])} />
      <p>
        My reader is manga-ocr, fine-tuned. As released it reads {n2(data.released)}% of these regions. My linker is a set of rules, not a trained model.
        manga-ocr was first trained on manga that includes six of the ten test volumes. On the four it never saw, my reader still
        gains {n2(finding.reader_alone.points)} points alone ({n2(finding.reader_alone.from)} to {n2(finding.reader_alone.to)})
        and {n2(finding.reader_end_to_end.points)} end to end ({finding.reader_end_to_end["95%"].map(n2).join(" to ")}).
      </p>

      <h2 id="worth">What one more point of each stage is worth</h2>
      <Table head={["One more point of", "Adds, end to end"]} numbers={1} narrow
        rows={slope.map(([name, s]) => [<b key="n">{name}</b>, <span key="v">{n2(s.value)}<Between range={s["95%"]} /></span>])} />
      <p>Measured on the baseline chain by fixing a random tenth of one stage's mistakes.</p>

      <h2 id="losses">Where the words are lost</h2>
      <p>Each wrong word is put down to the first stage that broke it.</p>
      <Table head={["Chain", "Not found", "Misread", "Joined wrongly", "Right"]} numbers={1}
        rows={stage.map(([name, s]) => [<b key="n">{name}</b>, ...[s.lost.detection, s.lost.recognition, s.lost.link, s.right].map((v) => <span key={v}>{count(v)}<small className="range">{share(v, s.words)}</small></span>)])} />

      <h3>My detector misses small lettering</h3>
      <Table head={["Size of the sound effect", "Regions", "DBNet++ finds", "Mine finds"]} numbers={1}
        rows={errors.detection_by_size.map((s) => [s.to ? (s.from ? `${s.from} to ${s.to} pixels` : `Under ${s.to} pixels`) : `Over ${s.from} pixels`, count(s.regions), share(s["DBNet++"], s.regions), share(s.mine, s.regions)])} />
      <p>Size is the square root of the region's area, on a page 1,170 pixels high. DBNet++ is the authors' detector. Mine had about 7 hours of training on a laptop.</p>

      <h3>It also drops {dropped.dropped} regions by accident</h3>
      <p>
        My detector grows each region's outline before returning it. Sometimes that leaves a stray sliver next to the region, and my code then throws both away.
        Of the {dropped.dropped} regions lost this way on the test pages, {dropped.dropped_correct} were correct. Fixing it would move detection from {n2(dropped.published.H)} to {n2(dropped.fixed.H)}.
        I found it when the browser version kept a region that the Python version lost. The published numbers still include the bug.
      </p>

      <h3>On an unfamiliar page, the detector fails and the reader does not</h3>
      <p>
        One page was drawn for this project in a style that is in no training data. All mine reads 0 of its 4 words, and the baseline reads 2.
        That looks as if fine-tuning made the reader fragile, so I gave each reader the true regions of that page:
      </p>
      <Table head={["Reader", ...unfamiliar.drawn, "Right"]} japanese
        rows={Object.entries(unfamiliar.readings).map(([name, texts]) => [<b key="n">{name}</b>, ...texts.map((t, i) => <span key={i} className={t === unfamiliar.drawn[i] ? "" : "wrong"} lang="ja">{t}</span>), `${right(texts)} of ${texts.length}`])} />
      <p>
        The fine-tuned reader gets every piece right, and more of them than before fine-tuning. The words were lost earlier: my detector scored ザー and ガタ
        just under its confidence threshold. You can see this on the <a href="/">demo page</a>: choose “Unfamiliar lettering” and move the confidence slider to 62%.
        This is one page with five pieces. It explains a failure, but it is too small to measure how robust either model is.
      </p>

      <h3>What my reader gets wrong</h3>
      <p>
        Of {count(data.regions)} true regions it misreads {count(errors.reading.wrong)}: {Object.entries(errors.reading.kinds).map(([k, v]) => `${count(v)} with ${k}`).join(", ")}.
        The most common swap, ・ for a full stop, is hard to tell apart on the page. The rest are mostly pairs that differ by size or a small mark.
      </p>
      <div className="pair">
        <Table head={["Written", "Read as", "Times"]} numbers={2} japanese rows={errors.reading.swaps.map(([a, b, n]) => [<b key="a" lang="ja">{a}</b>, <span key="b" lang="ja">{b}</span>, n])} />
        <Table head={["Characters", "Regions", "Read right"]} numbers={1} rows={errors.reading.by_length.map((l) => [l.characters, count(l.regions), share(l.right, l.regions)])} />
      </div>

      <h2 id="time">Time per page</h2>
      <Table head={["System", "Runs on", "Detect", "Read", "Join", "Whole page", "Fastest to slowest"]} numbers={2}
        rows={[["My chain, Python", latency.mine], ["My chain, this website", latency.browser], ["Baseline, Python", latency.baseline]].map(([name, l]) => {
          const t = l as typeof latency.mine;
          return [<b key="n">{name as string}</b>, t.where, seconds(t.detect_s), seconds(t.read_s), t.link_s < 0.01 ? "under 0.01 s" : seconds(t.link_s), <b key="t">{seconds(t.total_s)}</b>, `${seconds(t.fastest_page_s)} to ${seconds(t.slowest_page_s)}`];
        })} />
      <p>
        Medians over the same {latency.mine.pages} free manga pages, on an M3 Pro MacBook on battery, one system at a time after a warm-up. Loading the models is not included.
        The website also reads the regions below the confidence threshold ({latency.browser.regions_read} instead of {latency.browser.regions}), so that the slider can work.
        This is not a fair race: the authors' detector had to run on the processor, because the library version their code needs can't run it on Apple's graphics chip.
      </p>

      <h2 id="check">Check it yourself</h2>
      <p>
        The code, the evaluation scripts and the saved results are in <a href="https://github.com/mayank-pillai-99/manga-sfx-reader">the repository</a>.
        This page is filled in by <code>scripts/make_results.py</code>. The manga images behind the benchmark are not included and need <a href="https://huggingface.co/datasets/hal-utokyo/Manga109">Manga109's own permission</a>.
      </p>
      </article>
    </main>
  );
}

function Table({ head, rows, numbers, narrow, japanese }: { head: string[]; rows: React.ReactNode[][]; numbers?: number; narrow?: boolean; japanese?: boolean }) {
  const number = (i: number) => numbers !== undefined && i >= numbers ? "number" : undefined;
  return (
    <div className="scroll">
      <table className={narrow ? "narrow" : undefined}>
        <thead><tr>{head.map((h, i) => <th key={i} scope="col" className={number(i)} lang={japanese && /[ぁ-ヿ]/.test(h) ? "ja" : undefined}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, k) => <tr key={k}>{r.map((c, i) => <td key={i} className={number(i)}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}
