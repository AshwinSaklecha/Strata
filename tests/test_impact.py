"""strata.impact: the Impact Lens (heat-health, kharif water stress, wind energy, flood risk). Hand-checkable cases."""
from __future__ import annotations

import math

import numpy as np
import pytest

from strata.core.grid import LAT, LON

LSM = np.zeros((32, 36), "f4")
LSM[(LAT[:, None] > 8) & (LAT[:, None] < 35) & (LON[None, :] > 68) & (LON[None, :] < 97)] = 1.0
OROG = np.zeros((32, 36), "f4")
STATIC = np.stack([LSM, OROG])
THETA = 2 * math.pi * 172 / 365  # late June


def _state(t2m=300.0, tp=5.0, u=3.0, v=3.0, msl=100500.0, tcwv=40.0, steps=10):
    s = np.empty((steps, 6, 32, 36), "f4")
    for c, val in enumerate((t2m, tp, u, v, msl, tcwv)):
        s[:, c] = val
    return s


# ---------------------------------------------------------------- geography
def test_regions_are_disjoint_land_masks_with_population():
    from strata.impact.geo import Geography

    g = Geography(STATIC)
    masks = np.stack([r.mask for r in g.regions])
    assert masks.sum(axis=0).max() <= 1                 # no cell in two regions
    assert (masks.any(axis=0) <= (LSM > 0.5)).all()      # land only
    assert g.population.sum() == pytest.approx(sum(r.population for r in g.regions if r.mask.any()), rel=1e-6)
    assert 1.0e9 < g.population.sum() < 1.6e9
    assert all(r.mask.any() for r in g.regions)


def test_wind_clusters_and_basins_inside_domain():
    from strata.impact.geo import BASINS, WIND_CLUSTERS, Geography

    g = Geography(STATIC)
    assert len(WIND_CLUSTERS) >= 6 and all(c.capacity_mw > 0 for c in WIND_CLUSTERS)
    assert sum(c.capacity_mw for c in WIND_CLUSTERS) > 40000
    assert len(BASINS) >= 6 and all(g.basin_mask(b).any() for b in BASINS)


# ---------------------------------------------------------------- physics helpers
def test_stull_wet_bulb_reference_value():
    from strata.impact.lenses import wet_bulb_stull

    # Stull (2011): T = 20 C, RH = 50 % -> Tw = 13.7 C
    assert float(wet_bulb_stull(np.array(20.0), np.array(50.0))) == pytest.approx(13.7, abs=0.1)


def test_power_curve_and_rayleigh_capacity_factor():
    from strata.impact.lenses import capacity_factor, power_curve

    assert power_curve(np.array([0.0, 2.9, 12.0, 20.0, 26.0])).tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]
    cf = capacity_factor(np.array([0.5, 4.0, 7.0, 10.0]))
    assert cf[0] < 0.01 and np.all(np.diff(cf) > 0) and cf[-1] < 1.0
    from strata.impact.lenses import _rayleigh_cf

    v = np.random.default_rng(0).uniform(0, 30, 200)
    np.testing.assert_allclose(capacity_factor(v), _rayleigh_cf(v), atol=2e-4)  # the lookup table is exact enough


def test_extraterrestrial_radiation_plausible():
    from strata.impact.lenses import extraterrestrial_radiation

    ra = extraterrestrial_radiation(THETA)          # [32] MJ/m2/day by latitude, near the June solstice
    # FAO-56 Annex 2 table, June: ~35.5 MJ/m2/day at 6 N rising to ~42 at 38 N
    assert ra.shape == (32,) and 35.0 < ra[0] < 36.5 and 41.0 < ra[-1] < 42.5 and np.all(np.diff(ra) > 0)


# ---------------------------------------------------------------- lenses
def test_heat_lens_counts_people_days():
    from strata.impact.geo import Geography
    from strata.impact.lenses import heat_lens

    g = Geography(STATIC)
    roll = _state(t2m=273.15 + 30.0, tcwv=20.0)
    clim = _state(t2m=273.15 + 30.0)
    calm = heat_lens(roll, clim, g)
    assert calm["people_days"] == 0.0
    hot = _state(t2m=273.15 + 36.0, tcwv=20.0)        # +6 K anomaly and >= 32 C everywhere
    res = heat_lens(hot, clim, g)
    assert res["people_days"] == pytest.approx(10 * g.population.sum(), rel=1e-6)
    assert res["map"].shape == (32, 36) and res["map"].max() == 10
    assert len(res["daily_people"]) == 10 and res["top_regions"]


def test_kharif_lens_dry_vs_wet():
    from strata.impact.geo import Geography
    from strata.impact.lenses import kharif_lens

    g = Geography(STATIC)
    clim = _state(tp=8.0)
    dry = kharif_lens(_state(tp=0.0), clim, THETA, g)
    wet = kharif_lens(_state(tp=40.0), clim, THETA, g)
    land = LSM > 0.5
    assert np.allclose(dry["map"][land], 1.0) and np.allclose(wet["map"][land], 0.0)
    assert dry["index"] == pytest.approx(1.0) and wet["index"] == pytest.approx(0.0)
    assert dry["rain_anomaly_pct"] == pytest.approx(-100.0)
    assert {r["id"] for r in dry["regions"]} == {r.id for r in g.regions}


def test_wind_lens_more_wind_more_energy():
    from strata.impact.geo import Geography
    from strata.impact.lenses import wind_lens

    g = Geography(STATIC)
    weak, strong = wind_lens(_state(u=1.0, v=1.0), g), wind_lens(_state(u=5.0, v=5.0), g)
    assert strong["gwh_total"] > weak["gwh_total"] > 0
    assert len(strong["clusters"]) == len(weak["clusters"]) and len(strong["daily_gwh"]) == 10


def test_flood_lens_categories_and_risk():
    from strata.impact.geo import Geography
    from strata.impact.lenses import flood_lens

    g = Geography(STATIC)
    roll = _state(tp=2.0)
    roll[2:5, 1, 15:18, 15:18] = 70.0                   # three heavy days on a 3x3 patch
    res = flood_lens(roll, STATIC, g)
    assert res["max_3day_mm"] == pytest.approx(210.0)
    assert res["heavy_cell_days"] == 27 and res["very_heavy_cell_days"] == 0
    assert res["map"][16, 16] > res["map"][0, 0]
    assert all("risk" in b for b in res["basins"])


def test_compute_impacts_and_delta():
    from strata.impact import compute_impacts, impact_delta

    clim = _state()
    base = compute_impacts(_state(), clim, THETA, STATIC)
    hot = compute_impacts(_state(t2m=273.15 + 36.0, tcwv=20.0, tp=0.0), clim, THETA, STATIC)
    assert set(base["summary"]) == {"heat", "kharif", "wind", "flood"}
    d = impact_delta(base["summary"], hot["summary"])
    assert d["heat"]["people_days"] > 0 and d["kharif"]["index"] > 0
    assert set(base["maps"]) == {"heat", "kharif", "wind", "flood"}
    for m in base["maps"].values():
        assert np.isfinite(m).all()
