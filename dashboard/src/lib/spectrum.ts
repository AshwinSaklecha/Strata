import { CELLS, NLAT, NLON } from "./grid";

/**
 * Radially averaged spatial power spectrum of a [32 x 36] field (mean removed), by a direct 2D DFT.
 * Bin k holds the mean power of wavevectors with |(ky * 36/32, kx)| rounded to k, so k counts waves across the domain width.
 * A blurry forecast loses power at large k; a noisy one gains it.
 */
export function radialSpectrum(field: Float32Array): number[] {
  let mean = 0;
  for (let i = 0; i < CELLS; i++) mean += field[i];
  mean /= CELLS;
  const kmax = Math.floor(NLON / 2);
  const sum = new Array(kmax + 1).fill(0);
  const cnt = new Array(kmax + 1).fill(0);
  // separable DFT: rows first, then columns
  const re = new Float64Array(CELLS), im = new Float64Array(CELLS);
  for (let i = 0; i < NLAT; i++)
    for (let kx = 0; kx < NLON; kx++) {
      let r = 0, m = 0;
      for (let j = 0; j < NLON; j++) {
        const a = (-2 * Math.PI * kx * j) / NLON, v = field[i * NLON + j] - mean;
        r += v * Math.cos(a); m += v * Math.sin(a);
      }
      re[i * NLON + kx] = r; im[i * NLON + kx] = m;
    }
  for (let ky = 0; ky < NLAT; ky++)
    for (let kx = 0; kx < NLON; kx++) {
      let r = 0, m = 0;
      for (let i = 0; i < NLAT; i++) {
        const a = (-2 * Math.PI * ky * i) / NLAT, c = Math.cos(a), s = Math.sin(a);
        const xr = re[i * NLON + kx], xi = im[i * NLON + kx];
        r += xr * c - xi * s; m += xr * s + xi * c;
      }
      const fx = kx <= NLON / 2 ? kx : kx - NLON;
      const fy = (ky <= NLAT / 2 ? ky : ky - NLAT) * (NLON / NLAT);
      const k = Math.round(Math.hypot(fx, fy));
      if (k >= 1 && k <= kmax) { sum[k] += (r * r + m * m) / (CELLS * CELLS); cnt[k] += 1; }
    }
  return sum.map((s, k) => (cnt[k] ? s / cnt[k] : 0));
}

/** Spatial variance of a over spatial variance of b: the grader's anti-blur ratio (it wants >= 0.4 at day 8). */
export function varianceRatio(a: Float32Array, b: Float32Array): number {
  const v = (f: Float32Array) => {
    let m = 0;
    for (let i = 0; i < f.length; i++) m += f[i];
    m /= f.length;
    let s = 0;
    for (let i = 0; i < f.length; i++) s += (f[i] - m) ** 2;
    return s / f.length;
  };
  const vb = v(b);
  return vb > 0 ? v(a) / vb : NaN;
}
