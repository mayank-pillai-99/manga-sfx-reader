import Clipper, { type Path } from "clipper-lib";

import type { Point } from "./predictions";

export type { Point };

const toPath = (points: Point[], scale = 1): Path => points.map(([x, y]) => ({ X: Math.round(x * scale), Y: Math.round(y * scale) }));

/** Grow a polygon by a distance, as pyclipper does in the Python code. */
export function grow(points: Point[], distance: number): Point[][] {
  const clipper = new Clipper.ClipperOffset(2, 0.25);
  clipper.AddPath(toPath(points), Clipper.JoinType.jtRound, Clipper.EndType.etClosedPolygon);
  const out: Path[] = [];
  clipper.Execute(out, distance);
  return out.map((p) => p.map(({ X, Y }) => [X, Y]));
}

export function area(points: Point[]) {
  return Math.abs(signedArea(points));
}

function signedArea(points: Point[]) {
  return points.reduce((sum, [x, y], i) => {
    const [u, v] = points[(i + 1) % points.length];
    return sum + (x * v - u * y) / 2;
  }, 0);
}

export function perimeter(points: Point[]) {
  return points.reduce((sum, [x, y], i) => {
    const [u, v] = points[(i + 1) % points.length];
    return sum + Math.hypot(u - x, v - y);
  }, 0);
}

export function centroid(points: Point[]): Point {
  const total = signedArea(points);
  if (Math.abs(total) < 1e-9) return points[0];
  let [cx, cy] = [0, 0];
  points.forEach(([x, y], i) => {
    const [u, v] = points[(i + 1) % points.length];
    const cross = x * v - u * y;
    cx += (x + u) * cross;
    cy += (y + v) * cross;
  });
  return [cx / (6 * total), cy / (6 * total)];
}

function intersection(a: Point[], b: Point[]) {
  const clipper = new Clipper.Clipper();
  clipper.AddPath(toPath(a, 16), Clipper.PolyType.ptSubject, true);
  clipper.AddPath(toPath(b, 16), Clipper.PolyType.ptClip, true);
  const out: Path[] = [];
  const fill = Clipper.PolyFillType.pftNonZero;
  clipper.Execute(Clipper.ClipType.ctIntersection, out, fill, fill);
  return Math.abs(out.reduce((sum, p) => sum + Clipper.Clipper.Area(p), 0)) / 256;
}

/** Overlap of two regions: 1 is identical, 0 is apart. */
export function iou(a: Point[], b: Point[]) {
  const shared = intersection(a, b);
  return shared / (area(a) + area(b) - shared || 1);
}

/** How much of the smaller region the other one covers, from 0 to 1. */
export function covered(a: Point[], b: Point[]) {
  return intersection(a, b) / (Math.min(area(a), area(b)) || 1);
}

function toSegment([x, y]: Point, [ax, ay]: Point, [bx, by]: Point) {
  const [dx, dy] = [bx - ax, by - ay];
  const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(x - ax - t * dx, y - ay - t * dy);
}

/** Shortest distance between two polygons; 0 when they touch or overlap. */
export function distance(a: Point[], b: Point[]) {
  if (intersection(a, b) > 0) return 0;
  let best = Infinity;
  for (const [p, q] of [[a, b], [b, a]])
    for (const point of p)
      q.forEach((s, i) => { best = Math.min(best, toSegment(point, s, q[(i + 1) % q.length])); });
  return best;
}
