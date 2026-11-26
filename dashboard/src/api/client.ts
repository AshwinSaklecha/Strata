import { decode, type Encoded, type Tensor } from "../lib/codec";
import { halfToFloat } from "../lib/f16";

// The twin runs locally (python serve.py --port 8000). Override with ?api=http://host:port
export const API_BASE: string = (() => {
  const q = new URLSearchParams(window.location.search).get("api");
  return (q ?? `http://${window.location.hostname || "localhost"}:8000`).replace(/\/$/, "");
})();

export type ShockSpec =
  | { preset: string }
  | { components: { shape: string; channel: string; op: "add" | "scale"; amount: number; [k: string]: unknown }[] };

export interface ChannelMeta { name: string; unit: string; long_name: string; mean: number; std: number }
export interface Preset { id: string; label: string; description: string; official: boolean; spec: ShockSpec; box?: number[] }
export interface Meta {
  channels: ChannelMeta[];
  static: { land_sea_mask: number[][]; orography_m: number[][] };
  model: { name: string; kind: string; params?: number; receptive_field?: number; train_years?: number[]; calibrated_rain: boolean };
  presets: Preset[];
  limits: { max_steps: number; max_branches: number };
}

export interface Certificate {
  nonzero: boolean; localized: boolean; propagates: boolean; stable: boolean; no_teleport: boolean;
  near_frac_day1: number; far_frac_max: number; max_abs_z: number; points: number;
  total_energy: number[]; outside_energy: number[]; front_radius_cells: number[]; speed_km_per_day: number;
}

export type ImpactSummary = Record<string, Record<string, unknown>>;

export interface Branch {
  id: string;
  rollout: Tensor;
  diff: Tensor;
  pHeavy?: Tensor;
  causality: Certificate;
  impact?: ImpactSummary;
  impactDelta?: ImpactSummary;
  maxSigma: number;
  rawSigma: number; // largest response before the 4-sigma branch safety net
}

export interface MultiverseResult {
  base: Tensor;
  basePHeavy?: Tensor;
  baseImpact?: ImpactSummary;
  branches: Branch[];
  ms: number;
  model: string;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(API_BASE + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const js = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error(js.error ?? `HTTP ${r.status}`);
  return js as T;
}

export async function getMeta(): Promise<Meta> {
  const r = await fetch(API_BASE + "/v1/meta");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

const toList = (t: Float32Array, shape: number[]): unknown => {
  if (shape.length === 1) return Array.from(t.subarray(0, shape[0]), (v) => Math.round(v * 1e4) / 1e4);
  const step = shape.slice(1).reduce((a, b) => a * b, 1);
  return Array.from({ length: shape[0] }, (_, i) => toList(t.subarray(i * step, (i + 1) * step), shape.slice(1)));
};

export interface InitState { init: Float32Array; doy: [number, number] }

export async function runMultiverse(s: InitState, branches: { id: string; shock?: ShockSpec; perturbation?: Float32Array }[], steps = 10): Promise<MultiverseResult> {
  type Raw = {
    model_name: string; inference_ms: number;
    base: { rollout: Encoded; p_heavy?: Encoded; impact?: ImpactSummary };
    branches: { id: string; rollout: Encoded; diff: Encoded; p_heavy?: Encoded; causality: Certificate; impact?: ImpactSummary; impact_delta?: ImpactSummary; perturbation_max_sigma: number; raw_response_max_sigma: number }[];
  };
  const js = await post<Raw>("/v1/multiverse", {
    init_states: toList(s.init, [3, 6, 32, 36]), doy_sincos: s.doy, steps, format: "b64f16",
    return: ["rollout", "diff", "causality", "impact", "p_heavy"],
    branches: branches.map((b) => ({ id: b.id, shock: b.shock, perturbation: b.perturbation ? toList(b.perturbation, [6, 32, 36]) : undefined })),
  });
  return {
    base: decode(js.base.rollout), basePHeavy: js.base.p_heavy ? decode(js.base.p_heavy) : undefined, baseImpact: js.base.impact,
    branches: js.branches.map((b) => ({
      id: b.id, rollout: decode(b.rollout), diff: decode(b.diff), pHeavy: b.p_heavy ? decode(b.p_heavy) : undefined,
      causality: b.causality, impact: b.impact, impactDelta: b.impact_delta, maxSigma: b.perturbation_max_sigma,
      rawSigma: b.raw_response_max_sigma,
    })),
    ms: js.inference_ms, model: js.model_name,
  };
}

export interface EnsembleResult { p10: Tensor; p90: Tensor; mean: Tensor; pHeavy: Tensor; members: number; gamma: number; ms: number }

export async function runEnsemble(s: InitState, members = 16, steps = 10): Promise<EnsembleResult> {
  const js = await post<{ p10: Encoded; p90: Encoded; mean: Encoded; p_heavy_rain: Encoded; members: number; gamma: number; inference_ms: number }>(
    "/v1/ensemble", { init_states: toList(s.init, [3, 6, 32, 36]), doy_sincos: s.doy, steps, members, seed: 7, format: "b64f16" });
  return { p10: decode(js.p10), p90: decode(js.p90), mean: decode(js.mean), pHeavy: decode(js.p_heavy_rain), members: js.members, gamma: js.gamma, ms: js.inference_ms };
}

export async function getClimatology(doy: [number, number], steps = 10): Promise<Tensor> {
  const js = await post<{ climatology: Encoded }>("/v1/climatology", { doy_sincos: doy, steps, format: "b64" });
  return decode(js.climatology);
}

export interface Target { channel: string; day: number; region: { shape: "circle"; lat: number; lon: number; radius_deg: number } }

export async function runSensitivity(s: InitState, target: Target) {
  const js = await post<{ J: number; sensitivity: Encoded; cone: Encoded[]; inference_ms: number }>("/v1/sensitivity", {
    init_states: toList(s.init, [3, 6, 32, 36]), doy_sincos: s.doy, target, cone: true, format: "b64",
  });
  return { J: js.J, sensitivity: decode(js.sensitivity), cone: js.cone.map(decode), ms: js.inference_ms };
}

export interface InverseResult { J0: number; J_target: number; J: number; perturbation: Tensor; max_sigma: number; iterations: number; reached: boolean; trace: { iter: number; J: number }[]; ms: number }

export async function runInverse(s: InitState, target: Target, goal: { type: string; value: number },
  control: { region: { shape: string; lat: number; lon: number; radius_deg: number }; channels: string[]; max_sigma?: number }): Promise<InverseResult> {
  const js = await post<Omit<InverseResult, "perturbation" | "ms"> & { perturbation: Encoded; inference_ms: number }>("/v1/inverse", {
    init_states: toList(s.init, [3, 6, 32, 36]), doy_sincos: s.doy, target, goal, control, iterations: 40, format: "b64",
  });
  return { ...js, perturbation: decode(js.perturbation), ms: js.inference_ms };
}

// ------------------------------------------------------------------ scenario pack (static files, no server)
export interface Scenario { id: string; category: string; label: string; t0: string; peak: string; doy_sincos: [number, number]; file: string }
export interface ScenarioIndex { shape: number[]; offset: number[]; history: number; horizon: number; scenarios: Scenario[] }

export async function getScenarioIndex(): Promise<ScenarioIndex> {
  const r = await fetch("scenarios/index.json");
  if (!r.ok) throw new Error("scenario pack missing: run python scripts/export_scenarios.py");
  return r.json();
}

/** [13, 6, 32, 36]: 3 input days then 10 truth days, physical units. */
export async function getScenario(idx: ScenarioIndex, s: Scenario): Promise<Float32Array> {
  const buf = await (await fetch("scenarios/" + s.file)).arrayBuffer();
  const a = halfToFloat(new Uint16Array(buf));
  const per = 32 * 36;
  for (let i = 0; i < a.length; i++) a[i] += idx.offset[Math.floor(i / per) % 6];
  return a;
}

export interface Outlines { countries: { name: string; india: boolean; rings: number[][][] }[]; states: { name: string; rings: number[][][] }[] }
export async function getOutlines(): Promise<Outlines> {
  return (await fetch("geo/india.json")).json();
}
