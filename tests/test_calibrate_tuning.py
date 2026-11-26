"""strata.eval.calibrate: tuning the CSI-aware rain calibration against the grader's own metrics (training side)."""
from __future__ import annotations

import numpy as np
import pytest

from strata.engine.calibration import RAIN_THRESH, RainCalibration

LEADS = (1, 4, 8)


def _synthetic(n_win: int = 40, seed: int = 0):
    """Windows where the model's rain is a damped mean (heavy rain stuck at ~7 mm/day) but its probability head
    is informative: calibration should turn those cells into hits."""
    from strata.eval.calibrate import CalibData

    rng = np.random.default_rng(seed)
    shape = (n_win, 3, 32, 36)
    heavy = rng.random(shape) < 0.15
    true_tp = np.where(heavy, rng.uniform(12, 40, shape), rng.uniform(0, 6, shape)).astype("f4")
    pred_tp = np.where(heavy, rng.uniform(5, 9, shape), rng.uniform(0, 5, shape)).astype("f4")
    p = np.clip(np.where(heavy, rng.normal(0.65, 0.15, shape), rng.normal(0.15, 0.1, shape)), 0, 1).astype("f4")
    persist_tp = np.roll(true_tp, 5, axis=-1) * 0.9          # weakly skilful references
    clim_tp = np.full(shape, 4.0, "f4")
    # other channels: a fixed per-window, per-lead skill table (they are untouched by rain calibration)
    other_ss = np.full((n_win, 3, 5), 0.1)
    return CalibData(pred_tp=pred_tp, p_heavy=p, true_tp=true_tp, persist_tp=persist_tp, clim_tp=clim_tp,
                     other_ss_pooled=other_ss.mean(axis=1), other_ss_by_lead=other_ss, leads=LEADS)


def test_objective_identity_matches_direct_kit_scoring(kit):
    from monsoon_r1 import scoring as S

    from strata.eval.calibrate import evaluate_calibration

    d = _synthetic(6)
    res = evaluate_calibration(RainCalibration.identity(), d)
    # recompute one window's rain skill and CSI the grader's way
    w = 2

    def six(tp):  # the kit's rmse_lat wants full [leads, 6, 32, 36] states; rain is channel 1
        a = np.zeros((3, 6, 32, 36), "f4")
        a[:, 1] = tp
        return a

    r = S.rmse_lat(six(d.pred_tp[w]), six(d.true_tp[w]))
    rp = S.rmse_lat(six(d.persist_tp[w]), six(d.true_tp[w]))
    rc = S.rmse_lat(six(d.clim_tp[w]), six(d.true_tp[w]))
    ss_tp = 1 - r[1] / min(rp[1], rc[1])
    expected_ss = (ss_tp + d.other_ss_pooled[w].sum()) / 6
    assert res["ss_pooled_by_window"][w] == pytest.approx(expected_ss, rel=1e-5)
    c = S.csi_skill(S.csi(d.pred_tp[w], d.true_tp[w]), S.csi(d.persist_tp[w], d.true_tp[w]), S.csi(d.clim_tp[w], d.true_tp[w]))
    assert res["csi_skill_by_window"][w] == pytest.approx(c, rel=1e-6)


def test_calibrate_only_touches_graded_leads_in_the_data():
    from strata.eval.calibrate import apply_at_leads

    d = _synthetic(2)
    cal = RainCalibration(tau_up=[0.5] * 10, tau_down=[0.0] * 10, eps=[0.5] * 10)
    out = apply_at_leads(cal, d)
    assert out.shape == d.pred_tp.shape
    assert np.allclose(out[d.p_heavy >= 0.5].clip(max=RAIN_THRESH + 0.5), np.maximum(d.pred_tp[d.p_heavy >= 0.5], RAIN_THRESH + 0.5).clip(max=RAIN_THRESH + 0.5))


def test_tuning_improves_projected_points_and_turns_on():
    from strata.eval.calibrate import evaluate_calibration, tune

    d = _synthetic()
    base = evaluate_calibration(RainCalibration.identity(), d)
    cal, trace = tune(d, rounds=2)
    best = evaluate_calibration(cal, d)
    assert cal.active and len(cal.tau_up) == 10
    assert best["objective"] > base["objective"]
    assert best["mean_csi_skill"] > base["mean_csi_skill"] + 0.05
    assert trace and trace[-1]["objective"] == pytest.approx(best["objective"])


def test_full_lead_table_interpolates_between_graded_leads():
    from strata.eval.calibrate import expand_leads

    up, down, eps = expand_leads({1: (0.4, 0.1, 0.5), 4: (0.6, 0.0, 1.0), 8: (0.8, 0.2, 2.0)}, n=10)
    assert up[0] == 0.4 and up[3] == 0.6 and up[7] == 0.8 and up[9] == 0.8
    assert 0.4 < up[1] < up[2] < 0.6
    assert eps[4] == pytest.approx(1.25)


def test_disabled_rule_is_not_interpolated():
    """A rule switched off at a graded lead (tau_up > 1) must stay off nearby, not become a 'half-off' threshold."""
    from strata.eval.calibrate import expand_leads

    up, down, _ = expand_leads({1: (0.4, 0.0, 0.5), 4: (2.0, 0.0, 0.5), 8: (0.6, 0.0, 0.5)}, n=10)
    assert up[0] == 0.4 and up[3] == 2.0 and up[7] == 0.6
    assert all(u == 2.0 or u <= 1.0 for u in up)
