// The model grid: 32 latitudes (6.5..37.5 N, south to north) x 36 longitudes (65.5..100.5 E), 1 degree cells.
export const NLAT = 32;
export const NLON = 36;
export const CELLS = NLAT * NLON;
export const LAT0 = 6.5;
export const LON0 = 65.5;
export const CHANNELS = ["t2m", "tp", "u10", "v10", "msl", "tcwv"] as const;
export type Channel = (typeof CHANNELS)[number];
export const CH: Record<Channel, number> = { t2m: 0, tp: 1, u10: 2, v10: 3, msl: 4, tcwv: 5 };

// What the viewer picks: wind is a derived speed field from u10/v10.
export type View = "t2m" | "tp" | "wind" | "msl" | "tcwv";
export const VIEWS: { id: View; label: string; unit: string }[] = [
  { id: "t2m", label: "Temperature", unit: "°C" },
  { id: "tp", label: "Rain", unit: "mm/day" },
  { id: "wind", label: "Wind", unit: "m/s" },
  { id: "msl", label: "Pressure", unit: "hPa" },
  { id: "tcwv", label: "Moisture", unit: "kg/m²" },
];

/** One [32 x 36] plane (row 0 = south) of a [..., 6, 32, 36] tensor. */
export function plane(data: Float32Array, day: number, channel: number): Float32Array {
  const off = (day * 6 + channel) * CELLS;
  return data.subarray(off, off + CELLS);
}

/** The display field for a view on one day, in display units. */
export function viewField(data: Float32Array, day: number, view: View): Float32Array {
  const out = new Float32Array(CELLS);
  if (view === "wind") {
    const u = plane(data, day, 2);
    const v = plane(data, day, 3);
    for (let i = 0; i < CELLS; i++) out[i] = Math.hypot(u[i], v[i]);
    return out;
  }
  const src = plane(data, day, CH[view]);
  const [scale, shift] = view === "t2m" ? [1, -273.15] : view === "msl" ? [0.01, 0] : [1, 0];
  for (let i = 0; i < CELLS; i++) out[i] = src[i] * scale + shift;
  return out;
}

/** Difference of two views (branch - base), in display units. */
export function viewDiff(a: Float32Array, b: Float32Array, day: number, view: View): Float32Array {
  const fa = viewField(a, day, view);
  const fb = viewField(b, day, view);
  for (let i = 0; i < CELLS; i++) fb[i] -= fa[i];
  return fb;
}

export function latOf(i: number): number {
  return LAT0 + i;
}
export function lonOf(j: number): number {
  return LON0 + j;
}
export function cellOf(lat: number, lon: number): [number, number] {
  const i = Math.min(NLAT - 1, Math.max(0, Math.round(lat - LAT0)));
  const j = Math.min(NLON - 1, Math.max(0, Math.round(lon - LON0)));
  return [i, j];
}

/** cos(latitude) weights normalised to mean 1, as the grader weights RMSE. */
export const LAT_W: Float32Array = (() => {
  const w = new Float32Array(NLAT);
  let s = 0;
  for (let i = 0; i < NLAT; i++) s += (w[i] = Math.cos(((LAT0 + i) * Math.PI) / 180));
  for (let i = 0; i < NLAT; i++) w[i] /= s / NLAT;
  return w;
})();
