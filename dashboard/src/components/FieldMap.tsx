import { useEffect, useRef, type ReactNode } from "react";
import type { Outlines } from "../api/client";
import type { Scale } from "../lib/colormap";
import { contour } from "../lib/contour";
import { NLAT, NLON } from "../lib/grid";
import { bilinear, upsample } from "../lib/interp";

const UP = 6; // bicubic upsampling factor for the field image
const COS = Math.cos((22 * Math.PI) / 180); // plate carree with a 22 N standard parallel (linear, so the grid maps exactly)
const LON_W = 65, LON_E = 101, LAT_S = 6, LAT_N = 38;
const REDUCED = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

export interface Ring { radius: number; kind: "limit" | "front" }

interface Props {
  title: string;
  caption?: ReactNode;
  field: Float32Array | null;
  scale: Scale;
  outlines?: Outlines;
  wind?: { u: Float32Array; v: Float32Array } | null;
  region?: Uint8Array | null;
  dist?: Float32Array | null;
  rings?: Ring[];
  target?: { lat: number; lon: number; r: number } | null;
  probe?: [number, number] | null;
  onPick?: (lat: number, lon: number) => void;
  onHover?: (cell?: [number, number]) => void;
  busy?: boolean;
  cursor?: "crosshair" | "pointer" | "default";
}

interface Frame { x0: number; y0: number; k: number; w: number; h: number }

function frameFor(width: number, height: number): Frame {
  const k = Math.min(width / ((LON_E - LON_W) * COS), height / (LAT_N - LAT_S));
  const w = (LON_E - LON_W) * COS * k, h = (LAT_N - LAT_S) * k;
  return { x0: (width - w) / 2, y0: (height - h) / 2, k, w, h };
}
const px = (f: Frame, lon: number) => f.x0 + (lon - LON_W) * COS * f.k;
const py = (f: Frame, lat: number) => f.y0 + (LAT_N - lat) * f.k;
// grid coordinates (gi south->north from cell 0 centre, gj west->east) -> canvas
const gx = (f: Frame, gj: number) => px(f, 65.5 + gj);
const gy = (f: Frame, gi: number) => py(f, 6.5 + gi);

function fieldImage(field: Float32Array, scale: Scale): HTMLCanvasElement {
  const up = upsample(field, UP);
  const W = NLON * UP, H = NLAT * UP;
  const img = new ImageData(W, H);
  const lut = scale.ramp.lut;
  for (let p = 0; p < up.length; p++) {
    const t = scale.norm(up[p]);
    const k = Math.round((t < 0 ? 0 : t > 1 ? 1 : t) * 255) * 4;
    img.data[p * 4] = lut[k]; img.data[p * 4 + 1] = lut[k + 1]; img.data[p * 4 + 2] = lut[k + 2]; img.data[p * 4 + 3] = lut[k + 3];
  }
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  c.getContext("2d")!.putImageData(img, 0, 0);
  return c;
}

function drawRings(ctx: CanvasRenderingContext2D, f: Frame, segs: [number, number, number, number][]) {
  ctx.beginPath();
  for (const [a, b, c, d] of segs) {
    ctx.moveTo(gx(f, b), gy(f, a));
    ctx.lineTo(gx(f, d), gy(f, c));
  }
  ctx.stroke();
}

export function FieldMap(props: Props) {
  // draw() is also called from long-lived callbacks (ResizeObserver), so it must read the latest props via a ref
  const latest = useRef(props);
  latest.current = props;
  const p = props;
  const wrap = useRef<HTMLDivElement>(null);
  const base = useRef<HTMLCanvasElement>(null);
  const flow = useRef<HTMLCanvasElement>(null);
  const img = useRef<HTMLCanvasElement | null>(null);
  const size = useRef({ w: 0, h: 0, dpr: 1 });
  const windRef = useRef(p.wind);
  windRef.current = p.wind;

  // field image, rebuilt only when the field or its scale changes
  useEffect(() => {
    img.current = p.field ? fieldImage(p.field, p.scale) : null;
    draw();
  }, [p.field, p.scale]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(draw, [p.outlines, p.region, p.dist, p.rings, p.target, p.probe]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      size.current = { w: r.width, h: r.height, dpr };
      for (const c of [base.current!, flow.current!]) {
        c.width = Math.round(r.width * dpr);
        c.height = Math.round(r.height * dpr);
        c.style.width = `${r.width}px`;
        c.style.height = `${r.height}px`;
      }
      draw();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  function draw() {
    const c = base.current;
    if (!c || !size.current.w) return;
    const p = latest.current;
    const ctx = c.getContext("2d")!;
    const { w, h, dpr } = size.current;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const f = frameFor(w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(f.x0, f.y0, f.w, f.h);
    ctx.clip();
    ctx.fillStyle = "#121a38";
    ctx.fillRect(f.x0, f.y0, f.w, f.h);
    if (img.current) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img.current, f.x0, f.y0, f.w, f.h);
    }
    const o = p.outlines;
    if (o) {
      const path = (rings: number[][][]) => {
        ctx.beginPath();
        for (const r of rings) {
          r.forEach(([lon, lat], i) => (i ? ctx.lineTo(px(f, lon), py(f, lat)) : ctx.moveTo(px(f, lon), py(f, lat))));
          ctx.closePath();
        }
        ctx.stroke();
      };
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(220,227,242,0.16)";
      ctx.lineWidth = 0.6;
      o.states.forEach((s) => path(s.rings));
      ctx.strokeStyle = "rgba(220,227,242,0.32)";
      ctx.lineWidth = 0.8;
      o.countries.filter((x) => !x.india).forEach((x) => path(x.rings));
      ctx.strokeStyle = "rgba(236,241,252,0.85)";
      ctx.lineWidth = 1.3;
      o.countries.filter((x) => x.india).forEach((x) => path(x.rings));
    }
    if (p.region && p.region.some((v) => v)) {
      const m = Float32Array.from(p.region);
      ctx.strokeStyle = "rgba(242,165,49,0.95)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      drawRings(ctx, f, contour(m, 0.5));
      ctx.setLineDash([]);
    }
    if (p.dist && p.rings) {
      for (const r of p.rings) {
        ctx.strokeStyle = r.kind === "limit" ? "rgba(226,83,59,0.85)" : "rgba(242,247,255,0.9)";
        ctx.lineWidth = r.kind === "limit" ? 1.2 : 1.8;
        ctx.setLineDash(r.kind === "limit" ? [2, 4] : []);
        drawRings(ctx, f, contour(p.dist, r.radius));
      }
      ctx.setLineDash([]);
    }
    if (p.target) {
      ctx.strokeStyle = "#FFF1C9";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px(f, p.target.lon), py(f, p.target.lat), p.target.r * f.k, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (p.probe) {
      const [i, j] = p.probe;
      ctx.strokeStyle = "rgba(255,255,255,0.95)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px(f, 65 + j), py(f, 7 + i), f.k * COS, f.k);
    }
    ctx.restore();
  }

  // wind particles: short trails advected by the day's 10 m wind (skipped for reduced motion)
  useEffect(() => {
    if (REDUCED) return;
    const N = 900;
    const parts = Array.from({ length: N }, () => ({ i: Math.random() * (NLAT - 1), j: Math.random() * (NLON - 1), age: Math.random() * 80 }));
    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const c = flow.current;
      const wind = windRef.current;
      if (!c || !size.current.w) return;
      const ctx = c.getContext("2d")!;
      const { w, h, dpr } = size.current;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalCompositeOperation = "destination-in";
      ctx.fillStyle = "rgba(0,0,0,0.9)";
      ctx.fillRect(0, 0, w, h);
      ctx.globalCompositeOperation = "source-over";
      if (!wind) return;
      const f = frameFor(w, h);
      ctx.strokeStyle = "rgba(240,246,255,0.55)";
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      for (const q of parts) {
        const u = bilinear(wind.u, q.i, q.j), v = bilinear(wind.v, q.i, q.j);
        const ni = q.i + v * 0.011, nj = q.j + (u * 0.011) / COS;
        ctx.moveTo(gx(f, q.j), gy(f, q.i));
        ctx.lineTo(gx(f, nj), gy(f, ni));
        q.i = ni; q.j = nj; q.age += 1;
        if (q.age > 90 || ni < 0 || nj < 0 || ni > NLAT - 1 || nj > NLON - 1) {
          q.i = Math.random() * (NLAT - 1); q.j = Math.random() * (NLON - 1); q.age = 0;
        }
      }
      ctx.stroke();
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  function cellAt(e: React.MouseEvent): { lat: number; lon: number; cell?: [number, number] } {
    const r = wrap.current!.getBoundingClientRect();
    const f = frameFor(r.width, r.height);
    const lon = LON_W + (e.clientX - r.left - f.x0) / (COS * f.k);
    const lat = LAT_N - (e.clientY - r.top - f.y0) / f.k;
    const inside = lon >= LON_W && lon <= LON_E && lat >= LAT_S && lat <= LAT_N;
    return { lat, lon, cell: inside ? [Math.min(NLAT - 1, Math.floor(lat - LAT_S)), Math.min(NLON - 1, Math.floor(lon - LON_W))] : undefined };
  }

  return (
    <figure className="map">
      <figcaption className="map-head">
        <span className="map-title">{p.title}</span>
        {p.caption && <span className="map-caption">{p.caption}</span>}
      </figcaption>
      <div
        ref={wrap}
        className={`map-canvas${p.busy ? " is-busy" : ""}`}
        style={{ cursor: p.cursor ?? "default" }}
        onMouseMove={(e) => p.onHover?.(cellAt(e).cell)}
        onMouseLeave={() => p.onHover?.(undefined)}
        onClick={(e) => {
          const c = cellAt(e);
          if (c.cell && p.onPick) p.onPick(Math.round(c.lat * 2) / 2, Math.round(c.lon * 2) / 2);
        }}
      >
        <canvas ref={base} />
        <canvas ref={flow} className="map-flow" />
      </div>
    </figure>
  );
}
