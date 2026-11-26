import { describe, expect, it } from "vitest";
import { CELLS, NLAT, NLON } from "./grid";
import { radialSpectrum, varianceRatio } from "./spectrum";

describe("blur-o-meter maths", () => {
  it("a pure wave puts its power at its own wavenumber", () => {
    const f = new Float32Array(CELLS);
    for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) f[i * NLON + j] = Math.cos((2 * Math.PI * 6 * j) / NLON);
    const s = radialSpectrum(f);
    const peak = s.indexOf(Math.max(...s));
    expect(peak).toBe(6);
  });
  it("smoothing removes small-scale power but keeps large scales", () => {
    const f = new Float32Array(CELLS);
    for (let k = 0; k < CELLS; k++) f[k] = Math.sin(k * 12.9898) * 43758.5453 % 1;
    const g = new Float32Array(CELLS);
    for (let i = 0; i < NLAT; i++)
      for (let j = 0; j < NLON; j++) {
        let s = 0, n = 0;
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
          const ii = i + a, jj = j + b;
          if (ii >= 0 && jj >= 0 && ii < NLAT && jj < NLON) { s += f[ii * NLON + jj]; n++; }
        }
        g[i * NLON + j] = s / n;
      }
    const sf = radialSpectrum(f), sg = radialSpectrum(g);
    expect(sg[12] / sf[12]).toBeLessThan(0.3);
    expect(varianceRatio(g, f)).toBeLessThan(1);
    expect(varianceRatio(f, f)).toBeCloseTo(1, 6);
  });
});
