// The linking rules of linker/rules.py, with the settings and word counts that web/export/export.py saved.
import data from "../words.json";
import { area, centroid, distance } from "./geometry";
import type { Region } from "./predictions";

const TAIL = new Set("ッっンんーァィゥェォャュョヮぁぃぅぇぉゃゅょゎ~〜～・!！?？゛゜…");
const { gap, ratio, known, whole } = data.rules;
const counts = new Map(Object.entries(data.counts as Record<string, number>));
const seen = (word: string) => counts.get(word) ?? 0;

export function link(regions: Region[]): string[][] {
  const pairs: { apart: number; scale: number; first: Region; second: Region }[] = [];
  const shapes = regions.map((r) => ({ r, size: area(r.polygon), middle: centroid(r.polygon) }));
  shapes.forEach((a, i) => shapes.slice(i + 1).forEach((b) => {
    const [big, small] = [Math.max(a.size, b.size), Math.max(Math.min(a.size, b.size), 1)];
    const apart = distance(a.r.polygon, b.r.polygon) / Math.sqrt(Math.max(big, 1));
    if (apart > gap || big / small > ratio) return;
    const [dx, dy] = [b.middle[0] - a.middle[0], b.middle[1] - a.middle[1]];
    const forward = Math.abs(dx) > Math.abs(dy) ? dx > 0 : dy > 0;
    pairs.push({ apart, scale: big / small, first: forward ? a.r : b.r, second: forward ? b.r : a.r });
  }));
  pairs.sort((a, b) => a.apart - b.apart);

  const after = new Map<string, string>();
  const before = new Set<string>();
  for (const { first, second } of pairs) {
    if (after.has(first.id) || before.has(second.id) || !first.text || !second.text) continue;
    const joined = seen(first.text + second.text);
    if (!TAIL.has([...second.text][0]) && joined < known) continue;
    if (seen(first.text) > whole * joined) continue;
    let end = second.id; // never close a loop
    while (after.has(end)) end = after.get(end)!;
    if (end === first.id) continue;
    after.set(first.id, second.id);
    before.add(second.id);
  }
  return [...after.keys()].filter((id) => !before.has(id)).map((id) => {
    const chain = [id];
    while (after.has(chain.at(-1)!)) chain.push(after.get(chain.at(-1)!)!);
    return chain;
  });
}
