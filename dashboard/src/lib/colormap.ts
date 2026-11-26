import type { View } from "./grid";

export type RGB = [number, number, number];
type Stop = [number, string];

function hex(h: string): RGB {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** A colour ramp sampled into a 256-entry lookup table. */
export class Ramp {
  readonly lut: Uint8ClampedArray;
  constructor(readonly stops: Stop[], readonly alpha?: (t: number) => number) {
    this.lut = new Uint8ClampedArray(256 * 4);
    const cols = stops.map(([t, c]) => [t, hex(c)] as [number, RGB]);
    for (let k = 0; k < 256; k++) {
      const t = k / 255;
      let s = 0;
      while (s < cols.length - 2 && t > cols[s + 1][0]) s++;
      const [t0, c0] = cols[s];
      const [t1, c1] = cols[s + 1];
      const u = t1 > t0 ? Math.min(1, Math.max(0, (t - t0) / (t1 - t0))) : 0;
      for (let ch = 0; ch < 3; ch++) this.lut[k * 4 + ch] = c0[ch] + (c1[ch] - c0[ch]) * u;
      this.lut[k * 4 + 3] = Math.round(255 * (alpha ? alpha(t) : 1));
    }
  }
  css(t: number): string {
    const k = Math.round(Math.min(1, Math.max(0, t)) * 255) * 4;
    return `rgba(${this.lut[k]},${this.lut[k + 1]},${this.lut[k + 2]},${(this.lut[k + 3] / 255).toFixed(3)})`;
  }
}

// Monsoon palette: night indigo, rain teal, mist, saffron heat, vermilion extremes.
export const RAMPS = {
  thermal: new Ramp([[0, "#1B2A6B"], [0.25, "#2F6FA3"], [0.45, "#2BB3A8"], [0.6, "#E9E2C0"], [0.78, "#F2A531"], [1, "#C9352A"]]),
  // dry sinks into the panel colour; 10 mm/day (t ~ 0.29) is unmistakably teal; IMD heavy rain turns pale
  rain: new Ramp([[0, "#141c3c"], [0.09, "#16284a"], [0.2, "#185463"], [0.32, "#1F8A8A"], [0.52, "#2BB3A8"], [0.75, "#9FE3D4"], [1, "#FFFFFF"]]),
  wind: new Ramp([[0, "#101A3A"], [0.35, "#26507A"], [0.65, "#2BB3A8"], [1, "#E8F1FF"]]),
  pressure: new Ramp([[0, "#3B1F5E"], [0.35, "#2F4F8F"], [0.65, "#5FA8B8"], [1, "#E9E2C0"]]),
  moisture: new Ramp([[0, "#6B4A2B"], [0.3, "#A68A5B"], [0.55, "#2BB3A8"], [0.8, "#2F6FA3"], [1, "#1B2A6B"]]),
  diverging: new Ramp([[0, "#5FE0D2"], [0.25, "#1F8A8A"], [0.5, "#18213F"], [0.75, "#C77F1F"], [1, "#FFC765"]]),
  influence: new Ramp([[0, "#18213F"], [0.3, "#3A3F8F"], [0.6, "#B0569A"], [0.85, "#F2A531"], [1, "#FFF1C9"]]),
};

export interface Scale {
  ramp: Ramp;
  min: number;
  max: number;
  /** maps a value to [0, 1] */
  norm: (v: number) => number;
  ticks: number[];
  fmt: (v: number) => string;
}

function linear(ramp: Ramp, min: number, max: number, ticks: number[], digits = 0): Scale {
  return { ramp, min, max, norm: (v) => (v - min) / (max - min), ticks, fmt: (v) => v.toFixed(digits) };
}

/** Fixed scales per view so the three universes are always comparable. */
export function viewScale(view: View): Scale {
  switch (view) {
    case "t2m":
      return linear(RAMPS.thermal, -5, 42, [0, 10, 20, 30, 40]);
    case "tp": {
      // square-root scale so drizzle and downpours are both readable; IMD heavy-rain marks as ticks
      const max = 120;
      return { ramp: RAMPS.rain, min: 0, max, norm: (v) => Math.sqrt(Math.max(0, v) / max),
        ticks: [0, 2.5, 10, 35, 64.5, 115.6], fmt: (v) => (v < 10 ? v.toFixed(1) : v.toFixed(0)) };
    }
    case "wind":
      return linear(RAMPS.wind, 0, 16, [0, 4, 8, 12, 16]);
    case "msl":
      return linear(RAMPS.pressure, 994, 1024, [995, 1005, 1015, 1025]);
    case "tcwv":
      return linear(RAMPS.moisture, 0, 70, [0, 20, 40, 60]);
  }
}

/** Symmetric diverging scale around zero, sized to the robust maximum of |values|. */
export function divergingScale(values: Float32Array | null, floor: number, digits = 1): Scale {
  let m = floor;
  if (values && values.length) {
    const a = Array.from(values, Math.abs).sort((x, y) => x - y);
    m = Math.max(floor, a[Math.floor(0.99 * (a.length - 1))]);
  }
  const ticks = [-m, -m / 2, 0, m / 2, m];
  return { ramp: RAMPS.diverging, min: -m, max: m, norm: (v) => 0.5 + v / (2 * m), ticks,
    fmt: (v) => (v > 0 ? "+" : "") + v.toFixed(digits) };
}

export function magnitudeScale(values: Float32Array | null, ramp = RAMPS.influence): Scale {
  let m = 1e-9;
  if (values) for (const v of values) m = Math.max(m, Math.abs(v));
  return { ramp, min: 0, max: m, norm: (v) => Math.abs(v) / m, ticks: [0, m / 2, m], fmt: (v) => v.toPrecision(2) };
}

/** Smallest diff that is still worth showing, per view (display units). */
export const DIFF_FLOOR: Record<View, number> = { t2m: 0.3, tp: 1, wind: 0.3, msl: 0.3, tcwv: 0.5 };
