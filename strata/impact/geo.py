"""Coarse geography for the Impact Lens (inference side). Geography only, never weather.

Everything here is a deliberately coarse 1-degree approximation built from public, rounded figures:
  regions        state groups as lat/lon boxes (cell centres), claimed in priority order so no cell is counted twice,
                 restricted to land cells; each carries a rounded population and a share of India's kharif crop area
  wind clusters  the main installed wind-power areas, with rounded installed capacity (MW)
  basins         major river basins as boxes over land
Impact numbers are therefore relative risk indicators for comparing universes (Branch - Prime), not official
statistics. See docs/IMPACT.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid import box_mask


@dataclass(frozen=True)
class RegionDef:
    id: str
    label: str
    box: tuple            # (lat_min, lat_max, lon_min, lon_max) in degrees, cell centres inclusive
    population: float     # people (rounded public figure)
    kharif_share: float   # fraction of India's kharif sown area (rounded)


# priority order: small or well-bounded regions first, large catch-all regions last
REGION_DEFS = (
    RegionDef("kerala", "Kerala", (8.0, 12.8, 74.8, 77.5), 35e6, 0.005),
    RegionDef("tamil_nadu", "Tamil Nadu", (8.0, 13.5, 77.0, 80.5), 77e6, 0.02),
    RegionDef("karnataka", "Karnataka", (11.5, 18.5, 74.0, 78.4), 68e6, 0.07),
    RegionDef("telangana_ap", "Telangana & Andhra", (12.5, 19.9, 76.5, 85.0), 90e6, 0.08),
    RegionDef("maharashtra", "Maharashtra", (15.6, 22.0, 72.6, 80.9), 125e6, 0.14),
    RegionDef("gujarat", "Gujarat", (20.0, 24.7, 68.0, 74.5), 70e6, 0.06),
    RegionDef("punjab_haryana", "Punjab, Haryana & Delhi", (27.6, 32.5, 73.8, 77.6), 80e6, 0.05),
    RegionDef("himalaya_north", "J&K, Himachal & Uttarakhand", (29.5, 37.5, 72.5, 81.0), 35e6, 0.02),
    RegionDef("rajasthan", "Rajasthan", (23.0, 30.2, 69.4, 78.3), 80e6, 0.12),
    RegionDef("uttar_pradesh", "Uttar Pradesh", (24.5, 30.4, 77.0, 84.6), 240e6, 0.12),
    RegionDef("bihar", "Bihar", (24.3, 27.6, 83.3, 88.3), 125e6, 0.04),
    RegionDef("west_bengal", "West Bengal", (21.5, 27.3, 85.8, 89.9), 100e6, 0.05),
    RegionDef("northeast", "North-East", (22.0, 29.5, 89.6, 97.5), 45e6, 0.02),
    RegionDef("odisha", "Odisha", (17.8, 22.6, 81.4, 87.5), 46e6, 0.05),
    RegionDef("chhattisgarh_jharkhand", "Chhattisgarh & Jharkhand", (17.8, 25.3, 80.2, 87.9), 70e6, 0.06),
    RegionDef("madhya_pradesh", "Madhya Pradesh", (21.0, 26.9, 74.0, 82.8), 85e6, 0.12),
)


@dataclass(frozen=True)
class WindCluster:
    id: str
    label: str
    lat: float
    lon: float
    capacity_mw: float


WIND_CLUSTERS = (
    WindCluster("gujarat", "Kutch & Saurashtra", 22.5, 70.0, 11500.0),
    WindCluster("tamil_nadu", "Tirunelveli & Coimbatore", 8.5, 77.5, 10500.0),
    WindCluster("karnataka", "Chitradurga & Gadag", 14.5, 76.0, 6000.0),
    WindCluster("maharashtra", "Satara & Sangli", 17.5, 74.5, 5300.0),
    WindCluster("rajasthan", "Jaisalmer & Barmer", 26.5, 71.0, 5200.0),
    WindCluster("andhra", "Anantapur & Kurnool", 15.0, 77.5, 4100.0),
    WindCluster("madhya_pradesh", "Ratlam & Dewas", 23.0, 75.5, 3200.0),
)


@dataclass(frozen=True)
class Basin:
    id: str
    label: str
    box: tuple


BASINS = (
    Basin("ganga", "Ganga", (24.0, 30.5, 77.0, 88.0)),
    Basin("brahmaputra", "Brahmaputra", (25.0, 29.5, 89.5, 96.5)),
    Basin("godavari", "Godavari", (16.5, 22.0, 73.5, 82.5)),
    Basin("krishna", "Krishna", (13.5, 18.5, 73.5, 81.0)),
    Basin("mahanadi", "Mahanadi", (19.0, 23.5, 80.5, 86.5)),
    Basin("narmada", "Narmada", (21.5, 23.5, 72.5, 81.5)),
    Basin("cauvery", "Cauvery", (10.0, 13.5, 75.5, 79.5)),
    Basin("west_coast", "West-coast rivers", (8.5, 21.0, 72.5, 75.5)),
)


@dataclass
class Region:
    id: str
    label: str
    mask: np.ndarray
    population: float
    kharif_share: float


class Geography:
    """Region masks, a population grid (people per cell) and a kharif-area weight grid for one land-sea mask."""

    def __init__(self, static: np.ndarray):
        self.land = np.asarray(static[0]) > 0.5
        taken = np.zeros_like(self.land)
        self.population = np.zeros(self.land.shape, "f8")
        self.kharif = np.zeros(self.land.shape, "f8")
        self.regions: list[Region] = []
        for d in REGION_DEFS:
            m = box_mask(d.box) & self.land & ~taken
            if not m.any():
                continue
            taken |= m
            n = int(m.sum())
            self.population[m] = d.population / n
            self.kharif[m] = d.kharif_share / n
            self.regions.append(Region(d.id, d.label, m, d.population, d.kharif_share))

    def basin_mask(self, b: Basin) -> np.ndarray:
        return box_mask(b.box) & self.land
