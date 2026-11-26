"""Write MODEL_CARD.md for an exported core from its core.json and (optionally) a grader report.

  python scripts/make_model_card.py --export artifacts --report runs/core_v1_eval/grader_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def card(meta: dict, report: dict | None) -> str:
    m = meta["model"]
    lines = [
        f"# Model card: {meta['name']}",
        "",
        "Strata-Core: a bounded-receptive-field neural dynamical core (ConvNeXt blocks in a one-level U-Net, FiLM "
        "day-of-year conditioning) with physics features (semi-Lagrangian advection with a learned steering-wind "
        "scale, moisture-flux convergence, vorticity, divergence, pressure gradient) and a climatology anchor. "
        "Residual heads for t2m/u10/v10/msl/tcwv, an absolute softplus rain head and a heavy-rain probability head.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Parameters | {meta['params'] / 1e6:.2f} M |",
        f"| Widths / blocks | c0={m['c0']}, c1={m['c1']}; A={m['n_a']}, B={m['n_b']}, C={m['n_c']} |",
        f"| Receptive field per step | network {meta['network_receptive_field']} cells + advection "
        f"<= {m['adv_max_cells']:.0f} (+1 interpolation) = {meta['receptive_field']} cells |",
        f"| Training years | {meta['train_years'][0]}-{meta['train_years'][1]} (validation {meta['val_years'][0]}-{meta['val_years'][1]}) |",
        f"| Training iterations | {meta['iters']} |",
        f"| Best validation skill (pooled, vs min(persistence, climatology)) | {_f(meta['best_val'].get('ss_pooled'))} |",
        f"| Validation skill day 1 / 4 / 8 | {_f(meta['best_val'].get('ss_d1'))} / {_f(meta['best_val'].get('ss_d4'))} / "
        f"{_f(meta['best_val'].get('ss_d8'))} |",
    ]
    if report:
        ev = report["events"]
        fp, fl = ev["forecast_pooled"], ev["forecast_per_lead"]
        lines += [
            "",
            "## Local Stage-1 replica (organiser scoring code, unseen test years)",
            "",
            "| Part | Pooled | Per-lead |",
            "|---|---|---|",
            f"| RMSE skill | {_f(fp['mean_ss'])} ({fp['rmse_pts']:.1f}/30) | {_f(fl['mean_ss'])} ({fl['rmse_pts']:.1f}/30) |",
            f"| Heavy-rain CSI skill | {_f(fp['mean_csi_skill'])} ({fp['csi_pts']:.1f}/15) | |",
            f"| Anti-blur | {ev['blur_pts']:.1f}/10 | |",
            f"| Causality | {ev['causality_pts_mean']:.2f}/15 (min {ev['causality_pts_min']:.2f}) | |",
            f"| Projected auto points | {ev['auto_points_pooled']:.1f}/70 | {ev['auto_points_per_lead']:.1f}/70 |",
            f"| Hard gate | valid={ev['hard_gate']['valid_all']}, beats persistence d4={ev['hard_gate']['beats_persistence_day4']}, "
            f"shock ok={ev['hard_gate']['shock_response_ok']} | |",
            f"| Latency (in-process, 10 steps) | {ev['latency_ms']['mean']:.0f} ms mean | |",
        ]
    lines += ["", "Limits: see docs/MODEL.md section 10."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    d = Path(a.export)
    meta = json.loads((d / "core.json").read_text())
    rep = json.loads(Path(a.report).read_text()) if a.report else None
    (d / "MODEL_CARD.md").write_text(card(meta, rep))
    print(f"wrote {d / 'MODEL_CARD.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
