import type { Point } from "./predictions";

export type Correction = { time: string; page: string; reader: string; region: string; polygon: Point[]; read: string; corrected: string };

// The site has no server, so the log stays in the visitor's own browser.
const KEY = "corrections";

export function loadLog(): Correction[] {
  try {
    const log: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(log) ? log : [];
  } catch {
    return [];
  }
}

/** False when the browser refuses to store it, as in some private windows. */
export function saveLog(log: Correction[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(log));
    return true;
  } catch {
    return false;
  }
}
