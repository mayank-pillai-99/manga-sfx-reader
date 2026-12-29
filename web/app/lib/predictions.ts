export type Point = [number, number];

/** What a reader said, and how sure it was of each character where that is known. */
export type Reading = { text: string; sure?: number[] };
export type ReaderName = "tuned" | "released";

/** A region the detector scored, before the confidence threshold, with each reader's answer. */
export type Found = { id: string; polygon: Point[]; score: number; readings: Partial<Record<ReaderName, Reading>> };

/** One region as a chain ends up with it. */
export type Region = { id: string; polygon: Point[]; text: string; score: number; sure?: number[] };
export type PagePrediction = { regions: Region[]; links: string[][] };
export type Word = { key: string; regions: Region[]; text: string };

// A word is a link, or a region that is in no link. Same rule as evaluate.py.
export function toWords({ regions, links }: PagePrediction): Word[] {
  const byId = new Map(regions.map((r) => [r.id, r]));
  const linked = new Set(links.flat());
  const groups = [...links, ...regions.filter((r) => !linked.has(r.id)).map((r) => [r.id])];
  return groups.map((ids) => {
    const members = ids.map((id) => byId.get(id)!);
    return { key: ids.join("+"), regions: members, text: members.map((r) => r.text).join("") };
  });
}

export function centre({ polygon }: { polygon: Point[] }): Point {
  const xs = polygon.map((p) => p[0]), ys = polygon.map((p) => p[1]);
  return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
}
