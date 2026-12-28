declare module "clipper-lib" {
  export type IntPoint = { X: number; Y: number };
  export type Path = IntPoint[];
  export class ClipperOffset {
    constructor(miterLimit?: number, arcTolerance?: number);
    AddPath(path: Path, join: number, end: number): void;
    Execute(solution: Path[], delta: number): void;
  }
  export class Clipper {
    static Area(path: Path): number;
    AddPath(path: Path, type: number, closed: boolean): boolean;
    Execute(kind: number, solution: Path[], subject: number, clip: number): boolean;
  }
  export const JoinType: { jtRound: number };
  export const EndType: { etClosedPolygon: number };
  export const PolyType: { ptSubject: number; ptClip: number };
  export const ClipType: { ctIntersection: number };
  export const PolyFillType: { pftNonZero: number };
  const lib: {
    ClipperOffset: typeof ClipperOffset; Clipper: typeof Clipper; JoinType: typeof JoinType; EndType: typeof EndType;
    PolyType: typeof PolyType; ClipType: typeof ClipType; PolyFillType: typeof PolyFillType;
  };
  export default lib;
}
