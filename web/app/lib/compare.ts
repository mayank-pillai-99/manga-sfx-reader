import { iou } from "./geometry";
import type { PagePrediction, Region } from "./predictions";

export type Status = "same" | "reads" | "only";
export type Compared = { region: Region; status: Status; other?: string };

/** Pair up two models' regions. They are the same region when they overlap by more than half, as in the scorer. */
export function compare(shown: PagePrediction, other?: PagePrediction): { regions: Compared[]; missing: Region[] } {
  if (!other) return { regions: shown.regions.map((region) => ({ region, status: "same" })), missing: [] };
  const pairs = shown.regions.flatMap((a) => other.regions.map((b) => ({ a, b, overlap: iou(a.polygon, b.polygon) })))
    .filter((p) => p.overlap > 0.5).sort((p, q) => q.overlap - p.overlap);
  const match = new Map<string, Region>();
  const used = new Set<string>();
  for (const { a, b } of pairs)
    if (!match.has(a.id) && !used.has(b.id)) {
      match.set(a.id, b);
      used.add(b.id);
    }
  return {
    regions: shown.regions.map((region) => {
      const twin = match.get(region.id);
      return { region, status: !twin ? "only" : twin.text === region.text ? "same" : "reads", other: twin?.text };
    }),
    missing: other.regions.filter((r) => !used.has(r.id)),
  };
}
