// One page of the JSON that `python -m sfxread.evaluate` scores.
export type Region = { id: string; polygon: [number, number][]; text: string };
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

export function centre({ polygon }: Region): [number, number] {
  const xs = polygon.map((p) => p[0]);
  const ys = polygon.map((p) => p[1]);
  return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
}
