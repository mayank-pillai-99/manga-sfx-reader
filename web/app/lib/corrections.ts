import type { Point } from "./geometry";

export type Correction = { time: string; page: string; model: "baseline" | "mine"; region: string; polygon: Point[]; read: string; corrected: string };

const text = (v: unknown, max: number) => typeof v === "string" && v.length <= max;

export function isCorrection(v: unknown): v is Correction {
  const c = v as Correction;
  return !!c && typeof c === "object" && text(c.time, 40) && text(c.page, 300) && (c.model === "baseline" || c.model === "mine")
    && text(c.region, 40) && text(c.read, 200) && text(c.corrected, 200) && Object.keys(c).length === 7
    && Array.isArray(c.polygon) && c.polygon.length <= 2000
    && c.polygon.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite));
}
