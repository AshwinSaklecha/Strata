import type { Certificate as Cert, ImpactSummary } from "../api/client";
import { viewField, VIEWS, NLON } from "../lib/grid";
import { useStudio } from "../state/store";

const KM_PER_CELL = 111.2;

function Check({ ok, label, value, hint }: { ok: boolean; label: string; value: string; hint: string }) {
  return (
    <li className={ok ? "ok" : "no"} title={hint}>
      <span className="mark" aria-hidden>{ok ? "✓" : "✕"}</span>
      <span className="what">{label}</span>
      <span className="num">{value}</span>
    </li>
  );
}

/** The grader's own causality checks, evaluated live on this branch. */
export function Certificate({ cert, day, rawSigma = 0 }: { cert?: Cert; day: number; rawSigma?: number }) {
  if (!cert) return <section className="panel cert"><h2>Causality certificate</h2><p className="empty">Apply a shock to test it.</p></section>;
  const tot = cert.total_energy, out = cert.outside_energy;
  const peak = Math.max(1e-12, ...tot);
  return (
    <section className="panel cert">
      <h2>
        Causality certificate
        <span className="pts num">{cert.points.toFixed(2)} / 7.5</span>
      </h2>
      <ul>
        <Check ok={cert.nonzero} label="Responds" value={`${cert.max_abs_z.toFixed(2)}σ max`} hint="The shock changes the forecast somewhere (at least 0.001 standard deviations)" />
        <Check ok={cert.localized} label="Stays local on day 1" value={`${(cert.near_frac_day1 * 100).toFixed(0)}% near`} hint="At least 60% of the day-1 response lies within 3 cells of the shock" />
        <Check ok={cert.propagates} label="Spreads outward" value={`${(cert.speed_km_per_day).toFixed(0)} km/day`} hint="Energy outside the shock grows by days 4 to 8, without outrunning 8 cells per day" />
        <Check ok={cert.no_teleport} label="Never outruns physics" value={`${(cert.far_frac_max * 100).toFixed(1)}% beyond`} hint="Less than 5% of energy beyond 3 + 8(k+1) cells on any day k" />
        <Check ok={cert.stable} label="Stays stable" value={`${cert.max_abs_z.toFixed(2)}σ ≤ 5σ`} hint="No change larger than 5 standard deviations anywhere" />
      </ul>
      <div className="energy" aria-label="Response energy per day: total and outside the shock neighbourhood">
        {tot.map((t, k) => (
          <div key={k} className={`bar${k === day ? " now" : ""}`} title={`Day ${k + 1}: front ${(cert.front_radius_cells[k] * KM_PER_CELL).toFixed(0)} km`}>
            <span className="tot" style={{ height: `${(t / peak) * 100}%` }} />
            <span className="out" style={{ height: `${(out[k] / peak) * 100}%` }} />
          </div>
        ))}
      </div>
      {rawSigma > cert.max_abs_z + 0.05 && (
        <p className="legend-note">Safety net engaged: the raw response peaked at {rawSigma.toFixed(1)}σ and was soft-limited to 4σ per cell.</p>
      )}
      <p className="legend-note">
        <span className="sw tot" /> response energy <span className="sw out" /> beyond the shock&apos;s neighbourhood.
        Rings on the difference map: <span className="ring front" /> response front, <span className="ring limit" /> grader&apos;s speed limit.
      </p>
    </section>
  );
}

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0);
function signed(v: number, digits = 1, unit = "") {
  const s = Math.abs(v) < 0.5 * 10 ** -digits ? "±" : v > 0 ? "+" : "−";
  return `${s}${Math.abs(v).toFixed(digits)}${unit}`;
}
function people(v: number) {
  const a = Math.abs(v);
  return a >= 1e6 ? `${(a / 1e6).toFixed(1)} M` : a >= 1e3 ? `${(a / 1e3).toFixed(0)} k` : a.toFixed(0);
}
type Row = { id: string; label: string; [k: string]: unknown };
function topBy(rows: unknown, key: string, worseUp: boolean): Row | undefined {
  const list = (Array.isArray(rows) ? rows : []) as Row[];
  return [...list].sort((a, b) => (worseUp ? num(b[key]) - num(a[key]) : num(a[key]) - num(b[key])))[0];
}

/** Impact Lens: what the branch means for people, crops, the grid and rivers, against Timeline Prime. */
export function ImpactPanel({ delta, base }: { delta?: ImpactSummary; base?: ImpactSummary }) {
  if (!delta || !base) return <section className="panel impact"><h2>Impact lens</h2><p className="empty">Impacts appear once a branch is computed.</p></section>;
  const heat = delta.heat ?? {}, kh = delta.kharif ?? {}, wind = delta.wind ?? {}, flood = delta.flood ?? {};
  const pd = num(heat.people_days), wsi = num(kh.index), gwh = num(wind.gwh_total), f3 = num(flood.max_3day_mm);
  const baseGwh = num(base.wind?.gwh_total);
  const khRegion = topBy(kh.regions, "wsi", true);
  const windCluster = topBy(wind.clusters, "gwh", false);
  const basin = topBy(flood.basins, "risk", true);
  const rows = [
    { key: "heat", worse: pd > 0, icon: "🌡", title: "Heat stress",
      text: Math.abs(pd) < 5e4 ? "no change in dangerous-heat exposure" : `${signed(pd / 1e6, 1)} M people-days of dangerous heat`,
      sub: undefined },
    { key: "kharif", worse: wsi > 0, icon: "🌾", title: "Kharif water stress",
      text: `index ${signed(wsi * 100, 1)} points, rain ${signed(num(kh.rain_anomaly_pct), 0, "%")} vs normal`,
      sub: khRegion && Math.abs(num(khRegion.wsi)) > 0.005 ? `largest change: ${khRegion.label} ${signed(num(khRegion.wsi) * 100, 1)}` : undefined },
    { key: "wind", worse: gwh < 0, icon: "💨", title: "Wind power",
      text: `${signed(gwh, 1)} GWh over 10 days (${signed(baseGwh ? (100 * gwh) / baseGwh : 0, 1, "%")})`,
      sub: windCluster && Math.abs(num(windCluster.gwh)) > 0.05 ? `largest change: ${windCluster.label} ${signed(num(windCluster.gwh), 1)} GWh` : undefined },
    { key: "flood", worse: f3 > 0, icon: "🌊", title: "Flood risk",
      text: `peak 3-day rain ${signed(f3, 0)} mm`,
      sub: basin && Math.abs(num(basin.risk)) > 0.005 ? `riskiest change: ${basin.label} basin ${signed(num(basin.risk), 2)}` : undefined },
  ];
  return (
    <section className="panel impact">
      <h2>Impact lens <span className="h-sub">branch against prime</span></h2>
      <ul>
        {rows.map((r) => (
          <li key={r.key} className={r.worse ? "worse" : "better"}>
            <span className="icon" aria-hidden>{r.icon}</span>
            <div>
              <span className="what">{r.title}</span>
              <span className="text">{r.text}</span>
              {r.sub && <span className="sub">{r.sub}</span>}
            </div>
          </li>
        ))}
      </ul>
      <p className="legend-note">Coarse 1° geography and proxies: read these as relative risk between universes. Base heat exposure {people(num(base.heat?.people_days))} people-days.</p>
    </section>
  );
}

/** Values under the cursor in every universe, plus the 10-day series at that cell. */
export function Probe() {
  const { probe, result, view, day, data, ens } = useStudio();
  const meta = VIEWS.find((v) => v.id === view)!;
  if (!probe || !result) return <section className="panel probe"><h2>Probe</h2><p className="empty">Hover a map to read values at a cell.</p></section>;
  const [i, j] = probe;
  const k = i * NLON + j;
  const series = (d: Float32Array, offset = 0) => Array.from({ length: 10 }, (_, t) => viewField(d, t + offset, view)[k]);
  const prime = series(result.base.data), branch = series(result.branches[0].rollout.data);
  const truth = data ? series(data, 3) : null;
  // quantiles of a speed are not speeds of component quantiles, so no band for wind
  const band = ens && view !== "wind" ? { lo: series(ens.p10.data), hi: series(ens.p90.data) } : null;
  const pHeavy = ens ? ens.pHeavy.data[day * 32 * 36 + k] : null;
  const all = [...prime, ...branch, ...(truth ?? []), ...(band ? [...band.lo, ...band.hi] : [])];
  const lo = Math.min(...all), hi = Math.max(...all), span = hi - lo || 1;
  const y = (v: number) => 40 - ((v - lo) / span) * 36 - 2;
  const pts = (s: number[]) => s.map((v, t) => `${(t / 9) * 100},${y(v)}`).join(" ");
  const bandPts = band ? [...band.hi.map((v, t) => `${(t / 9) * 100},${y(v)}`), ...band.lo.map((v, t) => `${(t / 9) * 100},${y(v)}`).reverse()].join(" ") : "";
  return (
    <section className="panel probe">
      <h2>Probe <span className="h-sub">{(6.5 + i).toFixed(1)}°N {(65.5 + j).toFixed(1)}°E</span></h2>
      <dl>
        <div><dt>Prime</dt><dd className="num">{prime[day].toFixed(1)} {meta.unit}</dd></div>
        <div><dt>Branch</dt><dd className="num">{branch[day].toFixed(1)} {meta.unit}</dd></div>
        <div><dt>Difference</dt><dd className="num">{signed(branch[day] - prime[day], 2)}</dd></div>
        {truth && <div><dt>Observed</dt><dd className="num">{truth[day].toFixed(1)}</dd></div>}
        {pHeavy !== null && <div><dt>Heavy rain chance</dt><dd className="num">{Math.round(pHeavy * 100)}%</dd></div>}
      </dl>
      <svg viewBox="0 0 100 40" preserveAspectRatio="none" className="spark" aria-label="Ten-day series at this cell">
        {band && <polygon points={bandPts} className="s-band" />}
        {truth && <polyline points={pts(truth)} className="s-truth" />}
        <polyline points={pts(prime)} className="s-prime" />
        <polyline points={pts(branch)} className="s-branch" />
        <line x1={(day / 9) * 100} x2={(day / 9) * 100} y1={0} y2={40} className="s-now" />
      </svg>
      <p className="legend-note">
        <span className="sw prime" /> prime <span className="sw branch" /> branch {truth && <><span className="sw truth" /> observed</>}
        {band && <><span className="sw band" /> 80% range, {ens!.members}-member ensemble</>}
      </p>
    </section>
  );
}
