import { create } from "zustand";
import {
  getClimatology, getMeta, getOutlines, getScenario, getScenarioIndex, runEnsemble, runInverse, runMultiverse, runSensitivity,
  type EnsembleResult, type InitState, type InverseResult, type Meta, type MultiverseResult, type Outlines, type Scenario,
  type ScenarioIndex, type ShockSpec, type Target,
} from "../api/client";
import type { Tensor } from "../lib/codec";
import { CELLS, CH, NLAT, NLON, cellOf, type Channel, type View, LAT0, LON0 } from "../lib/grid";

export type Mode = "multiverse" | "adjoint" | "hindcast";

export interface Shock {
  label: string;
  spec?: ShockSpec;
  perturbation?: Float32Array;
  region: Uint8Array; // [32 x 36] cells the shock touches (for light-cone rings)
}

export interface Brush { channel: Channel; op: "add" | "scale"; amount: number; radius: number }

interface Sensitivity { target: Target; J: number; sensitivity: Tensor; cone: Tensor[]; ms: number }

interface State {
  mode: Mode;
  view: View;
  day: number;
  playing: boolean;
  meta?: Meta;
  outlines?: Outlines;
  index?: ScenarioIndex;
  scenario?: Scenario;
  data?: Float32Array; // [13, 6, 32, 36]
  initState?: InitState;
  clim?: Tensor;
  shock?: Shock;
  brush: Brush;
  result?: MultiverseResult;
  ens?: EnsembleResult; // uncertainty of Timeline Prime (absent when no B-matrix ships)
  busy: boolean;
  error?: string;
  probe?: [number, number];
  sens?: Sensitivity;
  inverse?: InverseResult;
  adjBusy: boolean;
  adjChannel: Channel;
  adjDay: number;
  boot: () => Promise<void>;
  selectScenario: (id: string) => Promise<void>;
  setShock: (s: Shock) => Promise<void>;
  paint: (lat: number, lon: number) => Promise<void>;
  setMode: (m: Mode) => void;
  setView: (v: View) => void;
  setDay: (d: number) => void;
  setPlaying: (p: boolean) => void;
  setBrush: (b: Partial<Brush>) => void;
  setProbe: (p?: [number, number]) => void;
  setAdj: (p: { channel?: Channel; day?: number }) => void;
  pickTarget: (lat: number, lon: number) => Promise<void>;
  designShock: (factor: number) => Promise<void>;
}

// ------------------------------------------------------------------ shock regions (client-side, mirrors the server)
function boxRegion(box: number[]): Uint8Array {
  const m = new Uint8Array(CELLS);
  for (let i = 0; i < NLAT; i++)
    for (let j = 0; j < NLON; j++) {
      const lat = LAT0 + i, lon = LON0 + j;
      if (lat >= box[0] && lat <= box[1] && lon >= box[2] && lon <= box[3]) m[i * NLON + j] = 1;
    }
  return m;
}

export function specRegion(spec: ShockSpec, meta?: Meta): Uint8Array {
  if ("preset" in spec) {
    const p = meta?.presets.find((x) => x.id === spec.preset);
    return p?.box ? boxRegion(p.box) : p && "components" in p.spec ? specRegion(p.spec) : new Uint8Array(CELLS);
  }
  const m = new Uint8Array(CELLS);
  for (const c of spec.components) {
    if (c.shape === "box") boxRegion(c.box as number[]).forEach((v, k) => (m[k] |= v));
    if (c.shape === "gaussian" || c.shape === "vortex") {
      // support radius mirrors the server: Gaussians are cut at 3 radii, vortex seeds at 4
      const lat = c.lat as number, lon = c.lon as number, r = (c.radius_deg as number) ?? 2;
      const reach = (c.shape === "vortex" ? 4 : 3) * r;
      const cos = Math.cos((lat * Math.PI) / 180);
      for (let i = 0; i < NLAT; i++)
        for (let j = 0; j < NLON; j++)
          if (Math.hypot(LAT0 + i - lat, (LON0 + j - lon) * cos) <= reach) m[i * NLON + j] = 1;
    }
  }
  return m;
}

function perturbationRegion(p: Float32Array): Uint8Array {
  const m = new Uint8Array(CELLS);
  for (let c = 0; c < 6; c++) for (let k = 0; k < CELLS; k++) if (p[c * CELLS + k] !== 0) m[k] = 1;
  return m;
}

const DEFAULT_SCENARIO_CATEGORY = "heavy_rain";

export const useStudio = create<State>((set, get) => ({
  mode: "multiverse",
  view: "tp",
  day: 0,
  playing: false,
  brush: { channel: "t2m", op: "add", amount: 3, radius: 2.5 },
  busy: false,
  adjBusy: false,
  adjChannel: "tp",
  adjDay: 5,

  boot: async () => {
    try {
      const [outlines, index] = await Promise.all([getOutlines(), getScenarioIndex()]);
      set({ outlines, index });
      const meta = await getMeta();
      set({ meta });
      // deep links for presenting: ?scenario=<id>&mode=adjoint&view=t2m&day=4&target=19,73&tday=5&design=2
      const q = new URLSearchParams(window.location.search);
      const wanted = index.scenarios.find((s) => s.id === q.get("scenario"));
      const first = wanted ?? index.scenarios.find((s) => s.category === DEFAULT_SCENARIO_CATEGORY) ?? index.scenarios[0];
      const mode = q.get("mode");
      if (mode === "multiverse" || mode === "adjoint" || mode === "hindcast") set({ mode });
      const view = q.get("view");
      if (view && ["t2m", "tp", "wind", "msl", "tcwv"].includes(view)) set({ view: view as View });
      if (q.get("tday")) set({ adjDay: Math.max(1, Math.min(10, Number(q.get("tday")))) });
      const preset = meta.presets.find((p) => p.id === q.get("shock"));
      if (preset) set({ shock: { label: preset.label, spec: preset.spec, region: specRegion(preset.spec, meta) } });
      await get().selectScenario(first.id);
      if (q.get("day")) get().setDay(Number(q.get("day")) - 1);
      const pr = q.get("probe")?.split(",").map(Number);
      if (pr && pr.length === 2 && pr.every(Number.isFinite)) set({ probe: cellOf(pr[0], pr[1]) });
      const tgt = q.get("target")?.split(",").map(Number);
      if (tgt && tgt.length === 2 && tgt.every(Number.isFinite)) {
        await get().pickTarget(tgt[0], tgt[1]);
        if (q.get("design")) await get().designShock(Number(q.get("design")));
        if (mode) set({ mode: mode as Mode });
      }
    } catch (e) {
      set({ error: `Cannot reach the twin at the API address. Start it with: python serve.py --port 8000 (${(e as Error).message})` });
    }
  },

  selectScenario: async (id) => {
    const { index, meta } = get();
    if (!index) return;
    const scenario = index.scenarios.find((s) => s.id === id);
    if (!scenario) return;
    const data = await getScenario(index, scenario);
    const initState: InitState = { init: data.slice(0, 3 * 6 * CELLS), doy: scenario.doy_sincos };
    set({ scenario, data, initState, day: 0, sens: undefined, inverse: undefined, result: undefined, ens: undefined });
    getClimatology(scenario.doy_sincos).then((clim) => set({ clim })).catch(() => undefined);
    runEnsemble(initState).then((ens) => get().scenario?.id === id && set({ ens })).catch(() => undefined);
    const shock = get().shock ?? { label: "Warm Bay of Bengal", spec: { preset: "warm_ocean" }, region: specRegion({ preset: "warm_ocean" }, meta) };
    await get().setShock(shock);
  },

  setShock: async (shock) => {
    const { initState } = get();
    set({ shock, busy: true, error: undefined });
    if (!initState) return set({ busy: false });
    try {
      const result = await runMultiverse(initState, [{ id: "branch", shock: shock.spec, perturbation: shock.perturbation }]);
      set({ result, busy: false });
    } catch (e) {
      set({ busy: false, error: (e as Error).message });
    }
  },

  paint: async (lat, lon) => {
    const { brush } = get();
    const spec: ShockSpec = { components: [{ shape: "gaussian", lat, lon, radius_deg: brush.radius, channel: brush.channel, op: brush.op, amount: brush.op === "scale" ? brush.amount / 100 : brush.amount }] };
    const sign = brush.amount > 0 ? "+" : "";
    const unit = brush.op === "scale" ? "%" : brush.channel === "t2m" ? " K" : brush.channel === "tp" ? " mm" : brush.channel === "msl" ? " Pa" : brush.channel === "tcwv" ? " kg/m²" : " m/s";
    await get().setShock({ label: `${brush.channel} ${sign}${brush.amount}${unit} at ${lat.toFixed(1)}°N ${lon.toFixed(1)}°E`, spec, region: specRegion(spec) });
  },

  setMode: (mode) => set({ mode }),
  setView: (view) => set({ view }),
  setDay: (day) => set({ day: Math.max(0, Math.min(9, day)) }),
  setPlaying: (playing) => set({ playing }),
  setBrush: (b) => set({ brush: { ...get().brush, ...b } }),
  setProbe: (probe) => set({ probe }),
  setAdj: (p) => set({ adjChannel: p.channel ?? get().adjChannel, adjDay: p.day ?? get().adjDay }),

  pickTarget: async (lat, lon) => {
    const { initState, adjChannel, adjDay } = get();
    if (!initState) return;
    const target: Target = { channel: adjChannel, day: adjDay, region: { shape: "circle", lat, lon, radius_deg: 1.6 } };
    set({ adjBusy: true, error: undefined, inverse: undefined });
    try {
      const r = await runSensitivity(initState, target);
      set({ sens: { target, ...r }, adjBusy: false });
    } catch (e) {
      set({ adjBusy: false, error: (e as Error).message });
    }
  },

  designShock: async (factor) => {
    const { initState, sens } = get();
    if (!initState || !sens) return;
    // control where the outcome is most sensitive, in temperature and moisture
    const s = sens.sensitivity.data;
    let best = 0, bi = 0, bj = 0;
    for (const ch of [CH.t2m, CH.tcwv])
      for (let k = 0; k < CELLS; k++) {
        const v = Math.abs(s[ch * CELLS + k]);
        const i = Math.floor(k / NLON), j = k % NLON;
        const far = Math.hypot(LAT0 + i - sens.target.region.lat, LON0 + j - sens.target.region.lon) > 2.5;
        if (v > best && far) { best = v; bi = i; bj = j; }
      }
    const control = { region: { shape: "gaussian", lat: LAT0 + bi, lon: LON0 + bj, radius_deg: 3 }, channels: ["t2m", "tcwv"], max_sigma: 2.0 };
    set({ adjBusy: true, error: undefined });
    try {
      const inv = await runInverse(initState, sens.target, { type: "relative", value: factor }, control);
      set({ inverse: inv, adjBusy: false });
      const label = `Designed: ×${factor} ${sens.target.channel} on day ${sens.target.day} at ${sens.target.region.lat.toFixed(1)}°N`;
      await get().setShock({ label, perturbation: inv.perturbation.data, region: perturbationRegion(inv.perturbation.data) });
    } catch (e) {
      set({ adjBusy: false, error: (e as Error).message });
    }
  },
}));
