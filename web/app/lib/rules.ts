// The linking rules of linker/rules.py, with the settings and word counts that web/export/export.py saved.
import data from "../words.json";
import { area, centroid, covered, distance } from "./geometry";
import type { PagePrediction, Region } from "./predictions";

const TAIL = new Set("ッっンんーァィゥェォャュョヮぁぃぅぇぉゃゅょゎ~〜～・!！?？゛゜…");
const { gap, ratio, known, whole } = data.rules;
const counts = new Map(Object.entries(data.counts as Record<string, number>));
const seen = (word: string) => counts.get(word) ?? 0;

/** Why two fragments were joined or left apart. `ok` is false for the first rule that said no. */
export type Decision = { first: Region; second: Region; ok: boolean; why: string };

const LOOK = 4; // rejected pairs further apart than this are not worth explaining

/** Join split words, closest fragments first, and keep the reason for every decision. */
export function link(regions: Region[]): { links: string[][]; decisions: Decision[] } {
  const pairs: { apart: number; scale: number; first: Region; second: Region }[] = [];
  const shapes = regions.map((r) => ({ r, size: area(r.polygon), middle: centroid(r.polygon) }));
  shapes.forEach((a, i) => shapes.slice(i + 1).forEach((b) => {
    const [big, small] = [Math.max(a.size, b.size), Math.max(Math.min(a.size, b.size), 1)];
    const apart = distance(a.r.polygon, b.r.polygon) / Math.sqrt(Math.max(big, 1));
    if (apart > LOOK) return;
    const [dx, dy] = [b.middle[0] - a.middle[0], b.middle[1] - a.middle[1]];
    const forward = Math.abs(dx) > Math.abs(dy) ? dx > 0 : dy > 0;
    pairs.push({ apart, scale: big / small, first: forward ? a.r : b.r, second: forward ? b.r : a.r });
  }));
  pairs.sort((a, b) => a.apart - b.apart);

  const after = new Map<string, string>();
  const before = new Set<string>();
  const decide = (apart: number, scale: number, first: Region, second: Region): [boolean, string] => {
    const word = first.text + second.text, joined = seen(word), tail = [...second.text][0];
    if (!first.text || !second.text) return [false, "one of them has no text"];
    if (apart > gap) return [false, `too far apart: the gap is ${apart.toFixed(1)} times the larger one's size, and the limit is ${gap}`];
    if (scale > ratio) return [false, `sizes too different: one is ${scale.toFixed(1)} times the other's area, and the limit is ${ratio}`];
    if (after.has(first.id) || before.has(second.id)) return [false, "one of them is already joined to something closer"];
    if (!TAIL.has(tail) && joined < known)
      return [false, `the text gives no reason to join: ${word} is a word ${joined} times in the training labels, and ${known} are needed`];
    if (seen(first.text) > whole * joined)
      return [false, `${first.text} is usually a word by itself: ${seen(first.text)} times in the training labels, against ${joined} for ${word}`];
    let end = second.id; // never close a loop
    while (after.has(end)) end = after.get(end)!;
    if (end === first.id) return [false, "joining them would make a loop"];
    return [true, TAIL.has(tail) ? `they are close, alike in size, and ${tail} rarely starts a word` : `they are close, alike in size, and ${word} is a word ${joined} times in the training labels`];
  };
  const decisions = pairs.map(({ apart, scale, first, second }) => {
    const [ok, why] = decide(apart, scale, first, second);
    if (ok) {
      after.set(first.id, second.id);
      before.add(second.id);
    }
    return { first, second, ok, why };
  });
  const links = [...after.keys()].filter((id) => !before.has(id)).map((id) => {
    const chain = [id];
    while (after.has(chain.at(-1)!)) chain.push(after.get(chain.at(-1)!)!);
    return chain;
  });
  return { links, decisions };
}

/** The chain's result at given thresholds. `overlap` is how much of a region a surer one may cover before it is dropped. */
export function settle(regions: Region[], confidence: number, overlap: number): PagePrediction & { decisions: Decision[] } {
  const kept: Region[] = [];
  for (const r of regions.filter((x) => x.score >= confidence).sort((a, b) => b.score - a.score))
    if (overlap >= 1 || kept.every((k) => covered(k.polygon, r.polygon) <= overlap)) kept.push(r);
  kept.sort((a, b) => regions.indexOf(a) - regions.indexOf(b));
  return { regions: kept, ...link(kept) };
}
