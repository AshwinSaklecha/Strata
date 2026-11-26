import { describe, expect, it } from "vitest";
import { decode } from "./codec";
import { halfToFloat } from "./f16";
import { RAMPS, divergingScale, viewScale } from "./colormap";
import { contour, distanceToMask } from "./contour";
import { CELLS, NLAT, NLON, cellOf, viewField } from "./grid";
import { bilinear, upsample } from "./interp";

const b64 = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes));

describe("f16", () => {
  it("decodes known half-precision values", () => {
    const h = new Uint16Array([0x0000, 0x3c00, 0xc000, 0x7bff, 0x3555]);
    const f = halfToFloat(h);
    expect(Array.from(f.slice(0, 4))).toEqual([0, 1, -2, 65504]);
    expect(f[4]).toBeCloseTo(0.33325, 4);
  });
});

describe("codec", () => {
  it("decodes nested lists with their shape", () => {
    const t = decode([[1, 2, 3], [4, 5, 6]]);
    expect(t.shape).toEqual([2, 3]);
    expect(Array.from(t.data)).toEqual([1, 2, 3, 4, 5, 6]);
  });
  it("decodes float32 base64", () => {
    const src = new Float32Array([1.5, -2.25, 100000]);
    const t = decode({ b64: b64(new Uint8Array(src.buffer)), shape: [3], dtype: "float32" });
    expect(Array.from(t.data)).toEqual([1.5, -2.25, 100000]);
  });
  it("adds per-channel offsets to float16 payloads", () => {
    // shape [2 channels, 1, 2]: values 1, 1 | -2, -2 with offsets 10 and 100000
    const h = new Uint16Array([0x3c00, 0x3c00, 0xc000, 0xc000]);
    const t = decode({ b64: b64(new Uint8Array(h.buffer)), shape: [2, 1, 2], dtype: "float16", offset: [10, 100000], channel_axis: -3 });
    expect(Array.from(t.data)).toEqual([11, 11, 99998, 99998]);
  });
});

describe("colormaps", () => {
  it("ramps hit their end colours", () => {
    expect(Array.from(RAMPS.thermal.lut.slice(0, 3))).toEqual([0x1b, 0x2a, 0x6b]);
    expect(Array.from(RAMPS.thermal.lut.slice(255 * 4, 255 * 4 + 3))).toEqual([0xc9, 0x35, 0x2a]);
  });
  it("diverging scale is symmetric and centred", () => {
    const s = divergingScale(new Float32Array([-3, 1, 2]), 0.5);
    expect(s.min).toBe(-s.max);
    expect(s.norm(0)).toBe(0.5);
  });
  it("rain scale is square-root and clamps negatives", () => {
    const s = viewScale("tp");
    expect(s.norm(0)).toBe(0);
    expect(s.norm(30)).toBeCloseTo(0.5, 5);
    expect(s.norm(-1)).toBe(0);
  });
});

describe("grid and interpolation", () => {
  it("converts units for display", () => {
    const d = new Float32Array(6 * CELLS);
    d.fill(300, 0, CELLS); // t2m in K
    d.fill(3, 2 * CELLS, 3 * CELLS);
    d.fill(4, 3 * CELLS, 4 * CELLS);
    expect(viewField(d, 0, "t2m")[0]).toBeCloseTo(26.85, 4);
    expect(viewField(d, 0, "wind")[5]).toBeCloseTo(5, 6);
  });
  it("upsampling keeps a constant field constant and flips rows to north-up", () => {
    const f = new Float32Array(CELLS).fill(7);
    expect(Array.from(new Set(upsample(f, 2)))).toEqual([7]);
    const g = new Float32Array(CELLS);
    for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) g[i * NLON + j] = i; // increases northward
    const up = upsample(g, 1);
    expect(up[0]).toBeCloseTo(NLAT - 1, 5); // first image row is the northernmost grid row
  });
  it("bilinear sampling interpolates", () => {
    const g = new Float32Array(CELLS);
    for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) g[i * NLON + j] = j;
    expect(bilinear(g, 3.3, 4.25)).toBeCloseTo(4.25, 6);
  });
  it("maps coordinates to cells", () => {
    expect(cellOf(6.5, 65.5)).toEqual([0, 0]);
    expect(cellOf(19.1, 72.8)).toEqual([13, 7]);
    expect(cellOf(-5, 200)).toEqual([0, NLON - 1]);
  });
});

describe("contours and distances", () => {
  it("distance to a single cell is Euclidean", () => {
    const m = new Uint8Array(CELLS);
    m[10 * NLON + 10] = 1;
    const d = distanceToMask(m);
    expect(d[10 * NLON + 10]).toBe(0);
    expect(d[13 * NLON + 14]).toBe(5);
  });
  it("a ring contour around a point stays at the requested radius", () => {
    const m = new Uint8Array(CELLS);
    m[16 * NLON + 18] = 1;
    const segs = contour(distanceToMask(m), 6);
    expect(segs.length).toBeGreaterThan(10);
    for (const [a, b] of segs) expect(Math.hypot(a - 16, b - 18)).toBeGreaterThan(5.3);
  });
});
