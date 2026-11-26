import { NLAT, NLON } from "./grid";

/** Euclidean distance (in cells) from every cell to the nearest cell of a mask, like the grader's teleport check. */
export function distanceToMask(mask: Uint8Array): Float32Array {
  const pts: [number, number][] = [];
  for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) if (mask[i * NLON + j]) pts.push([i, j]);
  const out = new Float32Array(NLAT * NLON).fill(Infinity);
  for (let i = 0; i < NLAT; i++)
    for (let j = 0; j < NLON; j++) {
      let best = Infinity;
      for (const [a, b] of pts) best = Math.min(best, (i - a) ** 2 + (j - b) ** 2);
      out[i * NLON + j] = Math.sqrt(best);
    }
  return out;
}

export type Segment = [number, number, number, number]; // gi0, gj0, gi1, gj1 in grid coordinates

/** Marching squares: line segments where a [32 x 36] field crosses `level`. */
export function contour(field: Float32Array, level: number): Segment[] {
  const segs: Segment[] = [];
  const v = (i: number, j: number) => field[i * NLON + j];
  const lerp = (a: number, b: number) => (a === b ? 0.5 : (level - a) / (b - a));
  for (let i = 0; i < NLAT - 1; i++)
    for (let j = 0; j < NLON - 1; j++) {
      const a = v(i, j), b = v(i, j + 1), c = v(i + 1, j + 1), d = v(i + 1, j);
      if (![a, b, c, d].every(Number.isFinite)) continue;
      const code = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (c > level ? 4 : 0) | (d > level ? 8 : 0);
      if (code === 0 || code === 15) continue;
      const S: [number, number] = [i, j + lerp(a, b)];
      const E: [number, number] = [i + lerp(b, c), j + 1];
      const N: [number, number] = [i + 1, j + lerp(d, c)];
      const W: [number, number] = [i + lerp(a, d), j];
      const add = (p: [number, number], q: [number, number]) => segs.push([p[0], p[1], q[0], q[1]]);
      switch (code) {
        case 1: case 14: add(S, W); break;
        case 2: case 13: add(S, E); break;
        case 3: case 12: add(W, E); break;
        case 4: case 11: add(E, N); break;
        case 6: case 9: add(S, N); break;
        case 7: case 8: add(W, N); break;
        case 5: add(S, E); add(W, N); break;
        case 10: add(S, W); add(E, N); break;
      }
    }
  return segs;
}
