/** Focus lines, the wedges manga draws around a moment of impact. They run from the panel's edge towards one point. */
export function FocusLines({ x, y }: { x: number; y: number }) {
  const width = 1200, height = 400, around = 2 * (width + height);
  const edge = (d: number): [number, number] => {
    const at = ((d % around) + around) % around;
    if (at < width) return [at, 0];
    if (at < width + height) return [width, at - width];
    if (at < 2 * width + height) return [2 * width + height - at, height];
    return [0, around - at];
  };
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647; // the same lines on every build and in every browser
  const wedges: string[] = [];
  for (let d = 0; d < around; d += 9 + random() * 26) {
    const half = 1 + random() * 4.5, reach = 0.3 + random() * 0.38;
    const [mx, my] = edge(d);
    const tip = [mx + (x - mx) * reach, my + (y - my) * reach];
    wedges.push([edge(d - half), tip, edge(d + half)].map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L"));
  }
  return (
    <svg className="focus" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      <path d={wedges.map((w) => `M${w}Z`).join("")} />
    </svg>
  );
}
