"""strata.data.events: data-driven event finder (no date tables anywhere)."""
from __future__ import annotations

import pytest

from strata.core.climatology import HarmonicClimatology
from strata.data.events import CATEGORIES, Event, find_events, random_t0s

from .synthetic import PLANTED, synthetic_archive


@pytest.fixture(scope="module")
def arc():
    return synthetic_archive()


@pytest.fixture(scope="module")
def clim(arc):
    return HarmonicClimatology.fit(arc.data, arc.thetas, n_harmonics=3)


def test_categories_mirror_the_hidden_suite():
    assert set(CATEGORIES) == {"monsoon_onset", "heavy_rain", "heatwave", "cyclone", "western_disturbance"}


@pytest.mark.parametrize("cat", sorted(PLANTED))
def test_planted_events_are_found(arc, clim, cat):
    evs = find_events(arc, clim, years=(2002, 2002), offset=2, horizon=10)
    ev = next(e for e in evs if e.category == cat)
    assert isinstance(ev, Event)
    assert abs(int(arc.doy[ev.peak]) - PLANTED[cat]) <= 1, (cat, int(arc.doy[ev.peak]))
    assert ev.t0 == ev.peak - 2
    assert ev.score > 0


def test_one_event_per_category_per_year(arc, clim):
    evs = find_events(arc, clim, years=(2001, 2003), offset=2, horizon=10)
    for cat in CATEGORIES:
        yrs = sorted(int(arc.years[e.peak]) for e in evs if e.category == cat)
        assert len(yrs) == len(set(yrs)) <= 3


def test_windows_never_leave_the_year_range(arc, clim):
    for e in find_events(arc, clim, years=(2002, 2002), offset=2, horizon=10):
        assert arc.years[e.t0 - 2] == 2002 and arc.years[e.t0 + 10] == 2002


def test_random_t0s_reproducible_and_valid(arc):
    a = random_t0s(arc, (2001, 2003), n=50, seed=3, horizon=10)
    b = random_t0s(arc, (2001, 2003), n=50, seed=3, horizon=10)
    assert list(a) == list(b) and len(set(a.tolist())) == 50
    assert a.min() >= 2 and a.max() + 10 < len(arc.data)
