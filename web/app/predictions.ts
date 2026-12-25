// The same JSON that `python -m sfxread.evaluate` scores.
export type Region = { id: string; polygon: [number, number][]; text: string };
export type PagePrediction = { regions: Region[]; links: string[][] };
export type Predictions = Record<string, PagePrediction>;
export type Word = { key: string; regions: Region[]; text: string };

export function parsePredictions(json: string): Predictions {
  const raw = JSON.parse(json);
  const pages = Object.entries(raw ?? {}) as [string, PagePrediction][];
  if (!pages.length) throw new Error("The file has no pages.");
  for (const [key, page] of pages) {
    if (!Array.isArray(page?.regions) || !Array.isArray(page?.links))
      throw new Error(`Page "${key}" needs "regions" and "links" lists.`);
    const ids = new Set(page.regions.map((r) => r.id));
    for (const r of page.regions)
      if (!Array.isArray(r.polygon) || typeof r.text !== "string")
        throw new Error(`Page "${key}", region "${r.id}" needs a polygon and a text.`);
    if (page.links.flat().some((id) => !ids.has(id)))
      throw new Error(`Page "${key}" links a region that does not exist.`);
  }
  return raw;
}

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
