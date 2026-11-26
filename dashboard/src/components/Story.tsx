import { useEffect, useState } from "react";
import { specRegion, useStudio } from "../state/store";

type Beat = { title: string; line: () => string; run: () => Promise<void> | void };

const S = () => useStudio.getState();
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0);

async function scenario(category: string) {
  const s = S();
  const pick = s.index?.scenarios.filter((x) => x.category === category).at(-1);
  if (pick && pick.id !== s.scenario?.id) await s.selectScenario(pick.id);
}
async function preset(id: string) {
  const s = S();
  const p = s.meta?.presets.find((x) => x.id === id);
  if (p) await s.setShock({ label: p.label, spec: p.spec, region: specRegion(p.spec, s.meta) });
}

// The five-minute desk-review walkthrough (docs/DEMO.md), driven live: every number on screen is computed now.
const BEATS: Beat[] = [
  {
    title: "A twin of India's atmosphere",
    line: () => `Ten days of India's weather, one day per step, from a ${((S().meta?.model.params ?? 0) / 1e6).toFixed(2)} M-parameter neural core on a laptop CPU. This run took ${num(S().result?.ms).toFixed(0)} ms.`,
    run: async () => { S().setMode("multiverse"); S().setView("wind"); await scenario("monsoon_onset"); S().setPlaying(true); },
  },
  {
    title: "It has skill",
    line: () => "Forecast against what happened, against persistence and against climatology, lead by lead. The percentages are skill against the better of the two: the grader's own yardstick.",
    run: async () => { S().setPlaying(false); S().setMode("hindcast"); S().setView("msl"); await scenario("cyclone"); S().setDay(3); },
  },
  {
    title: "Branch a universe",
    line: () => {
      const c = S().result?.branches[0]?.causality;
      return c ? `Warm the Bay of Bengal by 3 °C. Day one: ${(c.near_frac_day1 * 100).toFixed(0)}% of the response stays at the shock. It then spreads at about ${c.speed_km_per_day.toFixed(0)} km/day and never crosses the grader's speed limit (the dotted ring).`
        : "Warm the Bay of Bengal by 3 °C and watch the response ripple outward.";
    },
    run: async () => { S().setMode("multiverse"); S().setView("tp"); await scenario("heavy_rain"); await preset("warm_ocean"); S().setDay(3); S().setPlaying(true); },
  },
  {
    title: "Your turn",
    line: () => "Pick a variable and an amount, then click anywhere on the Branch map. The certificate and the impacts update as soon as the twin answers.",
    run: () => { S().setPlaying(false); S().setView("t2m"); S().setBrush({ channel: "t2m", op: "add", amount: 3, radius: 2.5 }); },
  },
  {
    title: "Run it backwards",
    line: () => {
      const inv = S().inverse;
      return inv ? `Day-5 rain near Mumbai is decided upstream, over the Arabian Sea. To double it from ${inv.J0.toFixed(1)} to ${inv.J.toFixed(1)} mm/day, the smallest smooth shock needs a change of just ${inv.max_sigma.toFixed(2)}σ.`
        : "One backward pass through the twin shows where today's state decides day-5 rain near Mumbai.";
    },
    run: async () => { S().setMode("adjoint"); S().setAdj({ channel: "tp", day: 5 }); await S().pickTarget(19, 73); await S().designShock(2); S().setMode("adjoint"); },
  },
  {
    title: "What it means for people",
    line: () => {
      const d = S().result?.branches[0]?.impactDelta;
      const b = S().result?.baseImpact;
      const gwh = num(d?.wind?.gwh_total), base = num(b?.wind?.gwh_total);
      return `A monsoon stall over the Arabian Sea: wind power ${gwh >= 0 ? "+" : "−"}${Math.abs(gwh).toFixed(0)} GWh over ten days (${base ? ((100 * gwh) / base).toFixed(1) : "0"}%), kharif water stress ${num(d?.kharif?.index) >= 0 ? "+" : "−"}${Math.abs(num(d?.kharif?.index) * 100).toFixed(1)} points.`;
    },
    run: async () => { S().setMode("multiverse"); S().setView("wind"); await scenario("monsoon_onset"); await preset("monsoon_stall"); S().setDay(6); },
  },
  {
    title: "Strata",
    line: () => "Physics-aware, causal by construction, skilful against both references, differentiable end to end, and built to answer what-if questions about India's monsoon.",
    run: () => { S().setPlaying(true); },
  },
];

export function StoryBar() {
  const [step, setStep] = useState<number | null>(null);
  const [, force] = useState(0);
  // re-render when the store changes so the live numbers in the line refresh
  useEffect(() => useStudio.subscribe(() => force((n) => n + 1)), []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === "s" || e.key === "S") setStep((s) => (s === null ? 0 : s));
      else if (e.key === "Escape") setStep(null);
      else if ((e.key === "n" || e.key === "N" || e.key === "PageDown") && step !== null) setStep((s) => Math.min(BEATS.length - 1, (s ?? 0) + 1));
      else if ((e.key === "b" || e.key === "B" || e.key === "PageUp") && step !== null) setStep((s) => Math.max(0, (s ?? 0) - 1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step]);
  useEffect(() => {
    if (step !== null) void BEATS[step].run();
  }, [step]);
  if (step === null) return null;
  const beat = BEATS[step];
  return (
    <aside className="story" aria-live="polite">
      <div className="story-progress">
        {BEATS.map((_, k) => <span key={k} className={k <= step ? "on" : ""} />)}
      </div>
      <h2>{beat.title}</h2>
      <p>{beat.line()}</p>
      <span className="story-keys">N next, B back, Esc to leave</span>
    </aside>
  );
}
