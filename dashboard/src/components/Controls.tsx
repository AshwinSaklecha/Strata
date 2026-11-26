import { useEffect } from "react";
import type { Scale } from "../lib/colormap";
import { VIEWS, type Channel } from "../lib/grid";
import { specRegion, useStudio, type Mode } from "../state/store";

export function Legend({ scale, unit }: { scale: Scale; unit: string }) {
  const stops = Array.from({ length: 24 }, (_, k) => scale.ramp.css(k / 23)).join(",");
  return (
    <div className="legend">
      <div className="legend-bar" style={{ background: `linear-gradient(90deg, ${stops})` }} />
      <div className="legend-ticks">
        {scale.ticks.map((t) => (
          <span key={t} style={{ left: `${Math.min(100, Math.max(0, scale.norm(t) * 100))}%` }}>{scale.fmt(t)}</span>
        ))}
      </div>
      <span className="legend-unit">{unit}</span>
    </div>
  );
}

const MODES: { id: Mode; label: string; key: string }[] = [
  { id: "multiverse", label: "Multiverse", key: "1" },
  { id: "adjoint", label: "Adjoint lab", key: "2" },
  { id: "hindcast", label: "Hindcast", key: "3" },
];
const CATEGORY_LABEL: Record<string, string> = {
  cyclone: "Cyclones", heatwave: "Heatwaves", heavy_rain: "Extreme rain", monsoon_onset: "Monsoon onset", western_disturbance: "Western disturbances",
};

function fmtDate(iso: string) {
  const d = new Date(iso + "T00:00:00Z");
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

export function TopBar() {
  const { index, scenario, selectScenario, mode, setMode, view, setView, result, meta, busy } = useStudio();
  const groups = new Map<string, typeof index extends undefined ? never : NonNullable<typeof index>["scenarios"]>();
  index?.scenarios.forEach((s) => groups.set(s.category, [...(groups.get(s.category) ?? []), s]));
  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-name">Strata</span>
        <span className="brand-sub">Climate twin of India</span>
      </div>
      <label className="scenario">
        <span className="sr-only">Scenario</span>
        <select value={scenario?.id ?? ""} onChange={(e) => selectScenario(e.target.value)}>
          {[...groups.entries()].map(([cat, list]) => (
            <optgroup key={cat} label={CATEGORY_LABEL[cat] ?? cat}>
              {list.map((s) => (
                <option key={s.id} value={s.id}>{`${s.label}, ${fmtDate(s.peak)}`}</option>
              ))}
            </optgroup>
          ))}
        </select>
      </label>
      <nav className="modes" aria-label="Mode">
        {MODES.map((m) => (
          <button key={m.id} className={mode === m.id ? "on" : ""} onClick={() => setMode(m.id)} title={`Shortcut ${m.key}`}>{m.label}</button>
        ))}
      </nav>
      <div className="views" role="radiogroup" aria-label="Variable">
        {VIEWS.map((v) => (
          <button key={v.id} role="radio" aria-checked={view === v.id} className={view === v.id ? "on" : ""} onClick={() => setView(v.id)}>{v.label}</button>
        ))}
      </div>
      <div className={`status${busy ? " is-busy" : ""}`} title={meta?.model.name}>
        <span className="dot" />
        <span>{meta ? (meta.model.kind === "neural" ? "Neural core" : "Statistical fallback") : "Connecting"}</span>
        {result && <span className="num">{result.ms.toFixed(0)} ms</span>}
      </div>
    </header>
  );
}

export function Timeline() {
  const { day, setDay, playing, setPlaying, scenario } = useStudio();
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      const d = useStudio.getState().day;
      useStudio.getState().setDay(d >= 9 ? 0 : d + 1);
    }, 900);
    return () => clearInterval(t);
  }, [playing]);
  const date = scenario ? new Date(new Date(scenario.t0 + "T00:00:00Z").getTime() + (day + 1) * 86400000) : null;
  return (
    <div className="timeline">
      <button className="play" onClick={() => setPlaying(!playing)} aria-label={playing ? "Pause" : "Play"}>{playing ? "❚❚" : "▶"}</button>
      <div className="days">
        {Array.from({ length: 10 }, (_, k) => (
          <button key={k} className={k === day ? "on" : k < day ? "past" : ""} onClick={() => setDay(k)} aria-label={`Day ${k + 1}`}>
            <span>{k + 1}</span>
          </button>
        ))}
      </div>
      <div className="when">
        <span className="when-day">Day {day + 1}</span>
        {date && <span className="when-date">{date.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })}</span>}
      </div>
    </div>
  );
}

const BRUSH_CHANNELS: { id: Channel; label: string; unitAdd: string }[] = [
  { id: "t2m", label: "Temperature", unitAdd: "K" },
  { id: "tcwv", label: "Moisture", unitAdd: "kg/m²" },
  { id: "u10", label: "East wind", unitAdd: "m/s" },
  { id: "v10", label: "North wind", unitAdd: "m/s" },
  { id: "msl", label: "Pressure", unitAdd: "Pa" },
];

export function ShockBar() {
  const { meta, shock, setShock, brush, setBrush, result } = useStudio();
  const chan = BRUSH_CHANNELS.find((c) => c.id === brush.channel)!;
  const sigma = result?.branches[0]?.maxSigma ?? 0;
  return (
    <div className="shockbar">
      <div className="presets">
        {meta?.presets.map((p) => (
          <button
            key={p.id}
            className={shock?.label === p.label ? "on" : ""}
            title={p.description}
            onClick={() => setShock({ label: p.label, spec: p.spec, region: specRegion(p.spec, meta) })}
          >
            {p.label}
            {p.official && <span className="tag">grader</span>}
          </button>
        ))}
      </div>
      <div className="brush">
        <span className="brush-hint">Or click the branch map to paint</span>
        <select value={brush.channel} onChange={(e) => setBrush({ channel: e.target.value as Channel })} aria-label="Brush variable">
          {BRUSH_CHANNELS.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
        </select>
        <select value={brush.op} onChange={(e) => setBrush({ op: e.target.value as "add" | "scale" })} aria-label="Brush mode">
          <option value="add">add</option>
          <option value="scale">scale %</option>
        </select>
        <input type="number" value={brush.amount} step={brush.op === "scale" ? 5 : 0.5} onChange={(e) => setBrush({ amount: Number(e.target.value) })} aria-label="Amount" />
        <span className="unit">{brush.op === "scale" ? "%" : chan.unitAdd}</span>
        <label className="radius">
          radius <input type="range" min={1} max={5} step={0.5} value={brush.radius} onChange={(e) => setBrush({ radius: Number(e.target.value) })} />
          <span className="num">{brush.radius}°</span>
        </label>
      </div>
      <div className="shock-now">
        <span className="shock-label">{shock?.label ?? "No shock"}</span>
        <span className={`ood ${sigma > 4 ? "far" : sigma > 2.5 ? "warn" : ""}`} title="Largest change, in standard deviations of that variable">
          {sigma.toFixed(1)}σ
        </span>
      </div>
    </div>
  );
}

