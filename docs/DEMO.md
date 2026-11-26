# Demo Playbook (desk review and finals)

## 1. Five-minute story (Story Mode drives the Studio)

Press **S** in the Studio to start, **N** for the next beat, **B** to go back, **Esc** to leave. Each beat sets the scenario, shock, mode and
view itself and shows the presenter line with numbers computed live (`dashboard/src/components/Story.tsx`). The implemented beats are:
hook (monsoon onset, wind), skill (Hindcast on a cyclone), branch (warm Bay of Bengal on extreme rain), your turn (brush), run it backwards
(Mumbai day-5 rain, "Double it"), impacts (monsoon stall), close. The table below is the original script.

| t | Beat | What we show | Line |
|---|---|---|---|
| 0:00 | **Hook** | Wind particles flowing over India; the Prime rollout plays 10 days | "This is India's atmosphere, simulated day by day by a 2-million-parameter twin on a laptop CPU in 40 milliseconds." |
| 0:40 | **Skill** | Hindcast Arena on a historical cyclone: forecast against truth, persistence, and climatology | "It beats both references at every lead, including heavy rain, and here is the blur-o-meter proving it doesn't smear into averages." |
| 1:30 | **Multiverse** | One-click `warm_ocean`, then three panels, diff, and light-cone rings | "Warm the Bay of Bengal by 3 °C. The response starts local, spreads at physical speed, and never teleports. Here is the grader's own certificate, live." |
| 2:30 | **Your turn** | Hand the brush to the judge | "Paint any shock you like." (certificate and impact update on release) |
| 3:15 | **Adjoint** | Click Mumbai, choose day-5 rain, and the influence cone flows upstream; then "Design shock" | "We can run the twin backwards: where must the ocean change for Mumbai to flood? The optimiser finds the smallest shock that does it." |
| 4:00 | **Impact** | Impact Lens deltas plus the ensemble fan | "A monsoon stall costs Gujarat 11% of its wind generation and pushes 2 million people into heat stress, with uncertainty bands." |
| 4:40 | **Close** | Architecture slide | "Physics-aware, causal by construction, skilful, uncertainty-aware, and built for decisions." |

## 2. Likely judge questions (prepare crisp answers with numbers)

1. *How do you prevent drift and blur?* Residual dynamics on a climatology anchor, multi-step training, a separate rain head with CSI calibration, and spectral and variance monitoring. Show the blur-o-meter.
2. *Why will a shock stay local?* The per-step receptive field is bounded by architecture (a CFL-like design); show the Jacobian test and the certificate.
3. *Why not a pretrained model?* ADR-001: input mismatch, compute budget, and the hackathon originality rule.
4. *What are your model's limits?* No upper air, regional boundaries, daily means, climate shift, and shock realism (MODEL.md §10).
5. *Is the ensemble calibrated?* The spread-skill ratio at day 4 on 2019 validation, plus a rank histogram.
6. *How do you know it is physical?* Advection features with a learned steering-wind scale, moisture-flux convergence in mm/day, the adjoint cone aligning with the monsoon flow, and stable long free runs.
7. *What happens if the judge's shock is absurd?* The OOD meter flags it, the safety net guarantees valid outputs, and responses are qualitative beyond 4σ.

## 3. Fallbacks

* Everything runs offline on the demo laptop: the server plus the Studio (`npm run build && npm run preview`; fonts are bundled).
* Deep links jump straight to a beat if Story Mode is not wanted (see docs/API.md §5).
* There is a pre-recorded 5-minute video of Story Mode in case hardware fails.
* There is a static export of key frames in the brief.
* If the neural core fails to load, the Statistical Twin keeps the Studio alive (and `/health` says so honestly).
