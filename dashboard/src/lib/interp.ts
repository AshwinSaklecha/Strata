import { NLAT, NLON } from "./grid";

function cubic(p0: number, p1: number, p2: number, p3: number, t: number): number {
  // Catmull-Rom
  return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);
}

/**
 * Bicubic upsampling of a [32 x 36] field (row 0 = south) to [32*f x 36*f], sampled at sub-cell centres.
 * Returned with row 0 = NORTH, ready for an image.
 */
export function upsample(field: Float32Array, f: number): Float32Array {
  const H = NLAT * f;
  const W = NLON * f;
  const out = new Float32Array(H * W);
  const at = (i: number, j: number) =>
    field[Math.min(NLAT - 1, Math.max(0, i)) * NLON + Math.min(NLON - 1, Math.max(0, j))];
  for (let y = 0; y < H; y++) {
    const gi = NLAT - 1 - ((y + 0.5) / f - 0.5); // grid row (south = 0) at this image row
    const i1 = Math.floor(gi);
    const ti = gi - i1;
    for (let x = 0; x < W; x++) {
      const gj = (x + 0.5) / f - 0.5;
      const j1 = Math.floor(gj);
      const tj = gj - j1;
      const rows = [-1, 0, 1, 2].map((di) =>
        cubic(at(i1 + di, j1 - 1), at(i1 + di, j1), at(i1 + di, j1 + 1), at(i1 + di, j1 + 2), tj),
      );
      out[y * W + x] = cubic(rows[0], rows[1], rows[2], rows[3], ti);
    }
  }
  return out;
}

/** Separable Gaussian blur of a [32 x 36] field with clamped edges (sigma in cells). */
export function gaussianBlur(field: Float32Array, sigma: number): Float32Array {
  if (sigma <= 0) return field.slice();
  const r = Math.ceil(3 * sigma);
  const k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-0.5 * ((i - r) / sigma) ** 2));
  const s = k.reduce((a, b) => a + b, 0);
  const w = k.map((v) => v / s);
  const tmp = new Float32Array(field.length);
  const out = new Float32Array(field.length);
  for (let i = 0; i < NLAT; i++)
    for (let j = 0; j < NLON; j++) {
      let acc = 0;
      for (let d = -r; d <= r; d++) acc += w[d + r] * field[i * NLON + Math.min(NLON - 1, Math.max(0, j + d))];
      tmp[i * NLON + j] = acc;
    }
  for (let i = 0; i < NLAT; i++)
    for (let j = 0; j < NLON; j++) {
      let acc = 0;
      for (let d = -r; d <= r; d++) acc += w[d + r] * tmp[Math.min(NLAT - 1, Math.max(0, i + d)) * NLON + j];
      out[i * NLON + j] = acc;
    }
  return out;
}

/** Bilinear sample at fractional grid coordinates (gi south->north, gj west->east). */
export function bilinear(field: Float32Array, gi: number, gj: number): number {
  const i0 = Math.max(0, Math.min(NLAT - 2, Math.floor(gi)));
  const j0 = Math.max(0, Math.min(NLON - 2, Math.floor(gj)));
  const ti = Math.max(0, Math.min(1, gi - i0));
  const tj = Math.max(0, Math.min(1, gj - j0));
  const a = field[i0 * NLON + j0];
  const b = field[i0 * NLON + j0 + 1];
  const c = field[(i0 + 1) * NLON + j0];
  const d = field[(i0 + 1) * NLON + j0 + 1];
  return (a * (1 - tj) + b * tj) * (1 - ti) + (c * (1 - tj) + d * tj) * ti;
}
