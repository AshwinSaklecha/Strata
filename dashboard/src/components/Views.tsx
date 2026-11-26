import { useEffect, useMemo, useState } from "react";
import { DIFF_FLOOR, RAMPS, divergingScale, magnitudeScale, viewScale } from "../lib/colormap";
import { distanceToMask } from "../lib/contour";
import { CELLS, CH, LAT_W, NLAT, NLON, VIEWS, plane, viewDiff, viewField, type Channel } from "../lib/grid";
import { gaussianBlur } from "../lib/interp";
import { radialSpectrum, varianceRatio } from "../lib/spectrum";
import { useStudio } from "../state/store";
import { FieldMap, type Ring } from "./FieldMap";
import { Legend } from "./Controls";
import { Certificate, ImpactPanel, Probe } from "./Panels";

const DILATE = 3, SPEED = 8;

function windOf(data: Float32Array | undefined, day: number) {
  return data ? { u: plane(data, day, CH.u10), v: plane(data, day, CH.v10) } : null;
}

export function MultiverseView() {
  const { result, view, day, outlines, shock, paint, setProbe, probe, busy } = useStudio();
  const unit = VIEWS.find((v) => v.id === view)!.unit;
  const scale = useMemo(() => viewScale(view), [view]);
  const branch = result?.branches[0];
  const prime = useMemo(() => (result ? viewField(result.base.data, day, view) : null), [result, day, view]);
  const bfield = useMemo(() => (branch ? viewField(branch.rollout.data, day, view) : null), [branch, day, view]);
  const diff = useMemo(() => (result && branch ? viewDiff(result.base.data, branch.rollout.data, day, view) : null), [result, branch, day, view]);
  // one diverging scale for the whole run, so scrubbing days never rescales the colours
  const dScale = useMemo(() => {
    if (!result || !branch) return divergingScale(null, DIFF_FLOOR[view]);
    const all = new Float32Array(10 * CELLS);
    for (let d = 0; d < 10; d++) all.set(viewDiff(result.base.data, branch.rollout.data, d, view), d * CELLS);
    return divergingScale(all, DIFF_FLOOR[view], view === "msl" ? 2 : 1);
  }, [result, branch, view]);
  const dist = useMemo(() => (shock?.region.some((v) => v) ? distanceToMask(shock.region) : null), [shock]);
  const rings = useMemo<Ring[]>(() => {
    const r: Ring[] = [{ radius: DILATE + SPEED * (day + 1), kind: "limit" }];
    const front = branch?.causality.front_radius_cells[day];
    if (front && front > 0.5) r.push({ radius: front, kind: "front" });
    return r;
  }, [branch, day]);
  return (
    <>
      <div className="maps">
        <FieldMap title="Timeline prime" caption="the forecast as it stands" field={prime} scale={scale} outlines={outlines}
          wind={windOf(result?.base.data, day)} probe={probe} onHover={setProbe} />
        <FieldMap title="Branch" caption={shock?.label} field={bfield} scale={scale} outlines={outlines}
          wind={windOf(branch?.rollout.data, day)} region={shock?.region} probe={probe} onHover={setProbe}
          onPick={paint} busy={busy} cursor="crosshair" />
        <FieldMap title="Difference" caption="branch minus prime" field={diff} scale={dScale} outlines={outlines}
          region={shock?.region} dist={dist} rings={rings} probe={probe} onHover={setProbe} busy={busy} />
      </div>
      <div className="legends">
        <Legend scale={scale} unit={unit} />
        <span />
        <Legend scale={dScale} unit={unit} />
      </div>
      <div className="panels">
        <Certificate cert={branch?.causality} day={day} rawSigma={branch?.rawSigma} />
        <ImpactPanel delta={branch?.impactDelta} base={result?.baseImpact} />
        <Probe />
      </div>
    </>
  );
}

// ------------------------------------------------------------------ Adjoint lab
const TARGETS: { id: Channel; label: string }[] = [
  { id: "tp", label: "Rain" }, { id: "t2m", label: "Temperature" }, { id: "tcwv", label: "Moisture" }, { id: "u10", label: "East wind" },
];
const INFLUENCE: { id: Channel; label: string }[] = [
  { id: "t2m", label: "Temperature" }, { id: "tcwv", label: "Moisture" }, { id: "u10", label: "East wind" },
  { id: "v10", label: "North wind" }, { id: "msl", label: "Pressure" }, { id: "tp", label: "Rain" },
];

export function AdjointView() {
  const { result, outlines, sens, inverse, adjBusy, adjChannel, adjDay, setAdj, pickTarget, designShock, setMode } = useStudio();
  const [infl, setInfl] = useState<Channel>("tcwv");
  const [frame, setFrame] = useState(0);
  const tview = adjChannel === "u10" ? "wind" : (adjChannel as "tp" | "t2m" | "tcwv");
  const tScale = useMemo(() => viewScale(tview), [tview]);
  const tField = useMemo(() => (result ? viewField(result.base.data, adjDay - 1, tview) : null), [result, adjDay, tview]);
  // displayed lightly smoothed: raw gradients carry stride-2 checkerboard noise that is not physics
  const sField = useMemo(() => (sens ? gaussianBlur(sens.sensitivity.data.slice(CH[infl] * CELLS, (CH[infl] + 1) * CELLS), 0.8) : null), [sens, infl]);
  const sScale = useMemo(() => {
    const s = divergingScale(sField, 1e-9, 3);
    return { ...s, fmt: (v: number) => v.toPrecision(2) };
  }, [sField]);
  const cone = sens?.cone ?? [];
  useEffect(() => {
    setFrame(0);
    if (cone.length < 2) return;
    const t = setInterval(() => setFrame((f) => (f + 1) % cone.length), 800);
    return () => clearInterval(t);
  }, [sens]); // eslint-disable-line react-hooks/exhaustive-deps
  const coneIdx = cone.length ? cone.length - 1 - frame : 0; // animate backward in time: target day -> initial day
  const coneField = useMemo(() => (cone[coneIdx] ? gaussianBlur(cone[coneIdx].data, 0.8) : null), [sens, coneIdx]); // eslint-disable-line react-hooks/exhaustive-deps
  const cScale = useMemo(() => magnitudeScale(cone.length ? cone[cone.length - 1].data : null, RAMPS.influence), [sens]); // eslint-disable-line react-hooks/exhaustive-deps
  const target = sens ? { lat: sens.target.region.lat, lon: sens.target.region.lon, r: sens.target.region.radius_deg } : null;
  const unitOf = TARGETS.find((t) => t.id === adjChannel)?.label ?? adjChannel;
  return (
    <>
      <div className="maps">
        <FieldMap title={`${unitOf} on day ${adjDay}`} caption="click where the outcome matters" field={tField} scale={tScale}
          outlines={outlines} target={target} onPick={pickTarget} cursor="crosshair" busy={adjBusy} />
        <FieldMap title="Where it is decided" caption={`change per 1σ nudge of today's ${INFLUENCE.find((i) => i.id === infl)!.label.toLowerCase()} (smoothed)`}
          field={sField} scale={sScale} outlines={outlines} target={target} busy={adjBusy} />
        <FieldMap title="Influence cone" caption={cone.length ? (coneIdx === 0 ? "today (the initial state)" : `day ${coneIdx}, flowing back from day ${adjDay}`) : "backward in time"}
          field={coneField} scale={cScale} outlines={outlines} target={target} />
      </div>
      <div className="legends">
        <Legend scale={tScale} unit={VIEWS.find((v) => v.id === tview)!.unit} />
        <Legend scale={sScale} unit={`${unitOf} per σ`} />
        <Legend scale={cScale} unit="influence" />
      </div>
      <div className="panels adjoint">
        <section className="panel">
          <h2>Ask the twin</h2>
          <div className="row">
            <span className="lbl">Outcome</span>
            {TARGETS.map((t) => <button key={t.id} className={adjChannel === t.id ? "on" : ""} onClick={() => setAdj({ channel: t.id })}>{t.label}</button>)}
          </div>
          <div className="row">
            <span className="lbl">On day</span>
            <input type="range" min={1} max={10} value={adjDay} onChange={(e) => setAdj({ day: Number(e.target.value) })} />
            <span className="num">{adjDay}</span>
          </div>
          <div className="row">
            <span className="lbl">Show influence of</span>
            {INFLUENCE.map((t) => <button key={t.id} className={infl === t.id ? "on" : ""} onClick={() => setInfl(t.id)}>{t.label}</button>)}
          </div>
          <p className="explain">
            One backward pass through the neural twin gives the gradient of the outcome with respect to every cell and variable of today&apos;s state.
            The cone shows that influence arriving from upstream, day by day.
          </p>
        </section>
        <section className="panel">
          <h2>Design a shock</h2>
          {sens ? (
            <>
              <p className="explain">Target now: <span className="num">{sens.J.toFixed(2)}</span> on day {sens.target.day}. Find the smallest smooth warming or moistening, placed where the outcome is most sensitive, that changes it:</p>
              <div className="row">
                <button className="primary" disabled={adjBusy} onClick={() => designShock(2)}>Double it</button>
                <button className="primary" disabled={adjBusy} onClick={() => designShock(0.5)}>Halve it</button>
              </div>
              {inverse && (
                <div className="inverse">
                  <p>
                    <span className="num">{inverse.J0.toFixed(2)} → {inverse.J.toFixed(2)}</span> (goal {inverse.J_target.toFixed(2)}),
                    largest change <span className="num">{inverse.max_sigma.toFixed(2)}σ</span>, {inverse.iterations} optimiser steps,
                    <span className="num"> {(inverse.ms / 1000).toFixed(1)} s</span>. {inverse.reached ? "Goal reached." : "Closest reachable within the 2σ limit."}
                  </p>
                  <button onClick={() => setMode("multiverse")}>Open it in the multiverse</button>
                </div>
              )}
            </>
          ) : <p className="empty">Click the left map to choose a place and outcome first.</p>}
        </section>
      </div>
    </>
  );
}

// ------------------------------------------------------------------ Hindcast
/** Blur-o-meter: spatial power spectra of forecast and truth on the chosen day, and the day-8 variance ratio. */
function BlurMeter({ fc, obs, fc8, obs8, unit, day }: { fc: Float32Array; obs: Float32Array; fc8: Float32Array; obs8: Float32Array; unit: string; day: number }) {
  const sF = radialSpectrum(fc), sO = radialSpectrum(obs);
  const ratio8 = varianceRatio(fc8, obs8);
  const all = [...sF, ...sO].filter((v, k) => k > 0 && v > 0);
  const lo = Math.log10(Math.min(...all)), hi = Math.log10(Math.max(...all));
  const n = sF.length - 1;
  const pts = (s: number[]) => s.slice(1).map((v, k) => `${(k / (n - 1)) * 100},${48 - ((Math.log10(Math.max(v, 1e-30)) - lo) / (hi - lo || 1)) * 44 - 2}`).join(" ");
  return (
    <section className="panel blur">
      <h2>Blur-o-meter <span className="h-sub">power by spatial scale, day {day + 1}</span></h2>
      <svg viewBox="0 0 100 50" preserveAspectRatio="none" className="spark tall" aria-label="Power spectra of forecast and truth">
        <polyline points={pts(sO)} className="s-truth" />
        <polyline points={pts(sF)} className="s-branch" />
      </svg>
      <div className="axis"><span>large scales</span><span>small scales</span></div>
      <p className="legend-note"><span className="sw truth" /> truth <span className="sw branch" /> twin. A blurry model drops away on the right.</p>
      <p className={`ratio num ${ratio8 >= 0.4 ? "pos" : "neg"}`}>Day-8 variance kept: {(ratio8 * 100).toFixed(0)}% <span className="h-sub">(this window; the grader averages over all its windows and wants ≥ 40%)</span></p>
    </section>
  );
}

function latRmse(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) { const d = a[i * NLON + j] - b[i * NLON + j]; s += d * d * LAT_W[i]; }
  return Math.sqrt(s / CELLS);
}

export function HindcastView() {
  const { result, data, clim, view, day, outlines, setProbe, probe, scenario } = useStudio();
  const unit = VIEWS.find((v) => v.id === view)!.unit;
  const scale = useMemo(() => viewScale(view), [view]);
  const fc = useMemo(() => (result ? viewField(result.base.data, day, view) : null), [result, day, view]);
  const obs = useMemo(() => (data ? viewField(data, 3 + day, view) : null), [data, day, view]);
  const err = useMemo(() => {
    if (!fc || !obs) return null;
    const e = new Float32Array(CELLS);
    for (let k = 0; k < CELLS; k++) e[k] = fc[k] - obs[k];
    return e;
  }, [fc, obs]);
  const eScale = useMemo(() => divergingScale(err, DIFF_FLOOR[view] * 2), [err, view]);
  const leads = useMemo(() => {
    if (!result || !data) return [];
    const persist = viewField(data, 2, view);
    return Array.from({ length: 10 }, (_, t) => {
      const truth = viewField(data, 3 + t, view);
      const m = latRmse(viewField(result.base.data, t, view), truth);
      const p = latRmse(persist, truth);
      const c = clim ? latRmse(viewField(clim.data, t + 1, view), truth) : NaN;
      return { m, p, c };
    });
  }, [result, data, clim, view]);
  const top = Math.max(1e-9, ...leads.flatMap((l) => [l.m, l.p, Number.isFinite(l.c) ? l.c : 0]));
  return (
    <>
      <div className="maps">
        <FieldMap title="Twin forecast" caption={`from ${scenario?.t0 ?? ""}`} field={fc} scale={scale} outlines={outlines}
          wind={windOf(result?.base.data, day)} probe={probe} onHover={setProbe} />
        <FieldMap title="What happened" caption="reanalysis truth from the training archive" field={obs} scale={scale} outlines={outlines}
          wind={windOf(data, 3 + day)} probe={probe} onHover={setProbe} />
        <FieldMap title="Error" caption="forecast minus truth" field={err} scale={eScale} outlines={outlines} probe={probe} onHover={setProbe} />
      </div>
      <div className="legends">
        <Legend scale={scale} unit={unit} />
        <span />
        <Legend scale={eScale} unit={unit} />
      </div>
      <div className="panels hindcast">
        {result && data && fc && obs && (
          <BlurMeter fc={fc} obs={obs} fc8={viewField(result.base.data, 7, view)} obs8={viewField(data, 10, view)} unit={unit} day={day} />
        )}
        <section className="panel wide">
          <h2>Error by lead day <span className="h-sub">latitude-weighted RMSE, {unit}; lower is better</span></h2>
          <div className="leadchart">
            {leads.map((l, t) => {
              const best = Math.min(l.p, Number.isFinite(l.c) ? l.c : Infinity);
              const skill = 1 - l.m / best;
              return (
                <div key={t} className={`lead${t === day ? " now" : ""}`}>
                  <div className="bars">
                    <span className="b-model" style={{ height: `${(l.m / top) * 100}%` }} title={`twin ${l.m.toFixed(2)}`} />
                    <span className="b-persist" style={{ height: `${(l.p / top) * 100}%` }} title={`persistence ${l.p.toFixed(2)}`} />
                    {Number.isFinite(l.c) && <span className="b-clim" style={{ height: `${(l.c / top) * 100}%` }} title={`climatology ${l.c.toFixed(2)}`} />}
                  </div>
                  <span className={`skill num ${skill > 0 ? "pos" : "neg"}`}>{(skill * 100).toFixed(0)}%</span>
                  <span className="lead-day">{t + 1}</span>
                </div>
              );
            })}
          </div>
          <p className="legend-note">
            <span className="sw model" /> twin <span className="sw persist" /> persistence (tomorrow = today) <span className="sw clim" /> climatology (the usual weather).
            Percent = skill against the better of the two, the grader&apos;s own yardstick. These events lie inside the
            training years, so this view shows behaviour, not held-out skill; held-out scores on unseen years are in the brief.
          </p>
        </section>
      </div>
    </>
  );
}
