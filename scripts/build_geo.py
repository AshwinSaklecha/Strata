"""Build the Studio's offline map outlines from Natural Earth (public domain) GeoJSON.

  python -I scripts/build_geo.py --countries ne_10m_admin_0_countries_ind.geojson \
                                 --states ne_50m_admin_1_states_provinces.geojson

Countries use Natural Earth's India point-of-view edition. Output: dashboard/public/geo/india.json with rings
clipped to the model domain's neighbourhood and simplified (Douglas-Peucker), coordinates rounded to 0.01 deg.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BBOX = (62.0, 104.0, 3.0, 41.0)  # lon_min, lon_max, lat_min, lat_max


def _dp(points, tol):
    """Douglas-Peucker simplification of a list of (lon, lat)."""
    if len(points) < 3:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = points[a], points[b]
        dx, dy = x2 - x1, y2 - y1
        norm = (dx * dx + dy * dy) ** 0.5 or 1e-12
        best, idx = -1.0, -1
        for i in range(a + 1, b):
            x0, y0 = points[i]
            d = abs(dy * x0 - dx * y0 + x2 * y1 - y2 * x1) / norm
            if d > best:
                best, idx = d, i
        if best > tol and idx > 0:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(points, keep) if k]


def _dp_ring(points, tol):
    """Closed rings start and end on the same point, which gives Douglas-Peucker a zero-length baseline: split the
    ring at the vertex farthest from the start and simplify the two halves."""
    x0, y0 = points[0]
    far = max(range(len(points)), key=lambda i: (points[i][0] - x0) ** 2 + (points[i][1] - y0) ** 2)
    if far in (0, len(points) - 1):
        return points
    return _dp(points[:far + 1], tol)[:-1] + _dp(points[far:], tol)


def _rings(geom):
    if geom is None:
        return []
    if geom["type"] == "Polygon":
        return geom["coordinates"]
    if geom["type"] == "MultiPolygon":
        return [r for poly in geom["coordinates"] for r in poly]
    return []


def _near(ring):
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return not (max(xs) < BBOX[0] or min(xs) > BBOX[1] or max(ys) < BBOX[2] or min(ys) > BBOX[3])


def _process(features, tol, keep_feature, name_key):
    out = []
    for f in features:
        props = f.get("properties", {})
        if not keep_feature(props):
            continue
        rings = []
        for r in _rings(f.get("geometry")):
            if len(r) < 4 or not _near(r):
                continue
            s = _dp_ring([(float(x), float(y)) for x, y in (p[:2] for p in r)], tol)
            if len(s) >= 4:
                rings.append([[round(x, 2), round(y, 2)] for x, y in s])
        if rings:
            out.append({"name": props.get(name_key) or props.get("NAME") or "", "rings": rings})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", default=str(ROOT / "dashboard" / "public" / "geo" / "india.json"))
    a = ap.parse_args(argv)
    countries = json.loads(Path(a.countries).read_text())["features"]
    states = json.loads(Path(a.states).read_text())["features"]
    res = {
        "source": "Natural Earth (public domain): admin-0 countries, India point of view; admin-1 states 1:50m",
        "countries": _process(countries, 0.03, lambda p: True, "NAME"),
        "states": _process(states, 0.04, lambda p: p.get("admin") == "India", "name"),
    }
    for c in res["countries"]:
        c["india"] = c["name"] == "India"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, separators=(",", ":")))
    n = sum(len(r) for c in res["countries"] + res["states"] for r in c["rings"])
    print(f"{len(res['countries'])} countries, {len(res['states'])} states, {n} points -> {a.out} "
          f"({Path(a.out).stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
