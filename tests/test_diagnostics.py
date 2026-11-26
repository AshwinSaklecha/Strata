"""strata.engine.diagnostics: re-implementation of the grader's dynamics checks, parity-tested against the kit."""
from __future__ import annotations

import numpy as np
import pytest

from strata.core import grid as G
from strata.engine import diagnostics as D

from .conftest import make_state

KEYS = ["finite", "nonzero", "stable", "near_frac_day1", "localized", "far_frac_max", "no_teleport", "propagates"]


def _diffuse(f, k=0.2):
    g = f.copy()
    g[1:-1, 1:-1] += k * (f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:] - 4 * f[1:-1, 1:-1])
    return g


def _case(kind: str, std):
    base = make_state(11, days=10)
    d = np.zeros_like(base)
    box = G.box_mask(G.BOX_BAY_OF_BENGAL)
    if kind == "spreading":
        f = box.astype("f4") * 2.0
        for k in range(10):
            f = _diffuse(_diffuse(_diffuse(f))) * 0.97
            d[k, 0] = f
            d[k, 5] = 1.5 * f
    elif kind == "global_flat":
        d[:, 0] = 0.5
    elif kind == "zero":
        pass
    elif kind == "teleport":
        d[0, 0][box] = 1.0
        d[0, 0][28:, :6] = 5.0  # far away on day 1
    elif kind == "explode":
        d[:, 4][:, box] = 10.0 * std[4]
    elif kind == "decaying_local":
        for k in range(10):
            d[k, 0][box] = 2.0 * 0.5 ** k
    return base, base + d


@pytest.mark.parametrize("kind", ["spreading", "global_flat", "zero", "teleport", "explode", "decaying_local"])
def test_causality_parity_with_kit(kit, std, kind):
    from monsoon_r1.scoring import causality_checks

    base, shock = _case(kind, std)
    theirs = causality_checks(base, shock, G.BOX_BAY_OF_BENGAL, std)
    ours = D.causality_certificate(base, shock, G.BOX_BAY_OF_BENGAL, std)
    for k in KEYS:
        if k in theirs:
            assert ours[k] == pytest.approx(theirs[k]), k


def test_certificate_accepts_mask_region(std):
    base, shock = _case("spreading", std)
    a = D.causality_certificate(base, shock, G.BOX_BAY_OF_BENGAL, std)
    b = D.causality_certificate(base, shock, G.box_mask(G.BOX_BAY_OF_BENGAL), std)
    for k in KEYS:
        assert a[k] == pytest.approx(b[k])


def test_certificate_extras(std):
    base, shock = _case("spreading", std)
    c = D.causality_certificate(base, shock, G.BOX_BAY_OF_BENGAL, std)
    assert len(c["total_energy"]) == 10 and len(c["outside_energy"]) == 10
    assert c["max_abs_z"] > 0 and "points" in c


def test_points_and_null_parity(kit, std):
    from monsoon_r1.scoring import causality_points, null_consistent

    res = [D.causality_certificate(*_case(k, std), G.BOX_BAY_OF_BENGAL, std) for k in ("spreading", "teleport")]
    for null_ok in (True, False):
        assert D.causality_points(res, null_ok) == pytest.approx(causality_points(res, null_ok))
    a = make_state(1, 10)
    assert D.null_consistent(a, a.copy(), std) is True
    assert null_consistent(a, a.copy(), std) is True
    b = a.copy()
    b[3, 0, 5, 5] += 1.0
    assert D.null_consistent(a, b, std) is False
    assert null_consistent(a, b, std) is False


def test_validity_and_variance_ratio_parity(kit):
    from monsoon_r1.scoring import validity, variance_ratio

    good = make_state(2, 10)
    bad = good.copy()
    bad[0, 1, 0, 0] = -1.0
    bad[1, 0, 0, 0] = 400.0
    nan = good.copy()
    nan[0, 0, 0, 0] = np.nan
    for x in (good, bad, nan, good[:5]):
        assert D.validity(x, 10) == validity(x, 10)
    np.testing.assert_allclose(D.variance_ratio(good[0], good[1]), variance_ratio(good[0], good[1]))
