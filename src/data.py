"""Load and shape the real airport network from OpenFlights data.

OpenFlights gives us *real* topology: real airports (with coordinates) and the
real directed routes that airlines actually fly between them. It does NOT give
schedules, tail numbers, crews or gates -- those are synthesized in
schedule.py. This module is strictly about the real, verifiable network.

Data files (already downloaded into ../data):
  airports.dat : id,name,city,country,IATA,ICAO,lat,lon,alt,tz,dst,tzname,type,src
  routes.dat   : airline,airline_id,src_iata,src_id,dst_iata,dst_id,codeshare,stops,equip
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Europe: a curated set of European countries, trimmed to a continental bounding
# box so overseas territories (Canaries, Azores, Madeira, French Guiana...) and
# far outliers (Iceland) don't stretch the map.
EUROPE_LON = (-11.0, 32.0)
EUROPE_LAT = (34.0, 62.0)

EUROPE_COUNTRIES = {
    "United Kingdom", "Ireland", "France", "Germany", "Spain", "Portugal",
    "Italy", "Netherlands", "Belgium", "Luxembourg", "Switzerland", "Austria",
    "Denmark", "Norway", "Sweden", "Finland", "Poland", "Czech Republic",
    "Slovakia", "Hungary", "Romania", "Bulgaria", "Greece", "Croatia",
    "Slovenia", "Serbia", "Turkey", "Estonia", "Latvia", "Lithuania",
    "Ukraine", "Bosnia and Herzegovina", "Albania", "Montenegro", "Malta",
    "Macedonia", "North Macedonia", "Moldova", "Kosovo",
}

EARTH_RADIUS_KM = 6371.0


@dataclass
class Airport:
    iata: str
    name: str
    city: str
    lat: float
    lon: float
    tz_offset: float  # hours from UTC (informational)
    # populated once the scoped network is built:
    out_neighbors: Set[str] = field(default_factory=set)
    in_neighbors: Set[str] = field(default_factory=set)

    @property
    def degree(self) -> int:
        return len(self.out_neighbors) + len(self.in_neighbors)


@dataclass
class Network:
    """A scoped, real airport network: airports + directed routes between them."""
    airports: Dict[str, Airport]
    routes: Set[Tuple[str, str]]  # directed (src_iata, dst_iata)

    def distance_km(self, a: str, b: str) -> float:
        return haversine_km(
            self.airports[a].lat, self.airports[a].lon,
            self.airports[b].lat, self.airports[b].lon,
        )

    def hubs_by_degree(self, top: int) -> List[str]:
        return [a for a, _ in sorted(
            self.airports.items(), key=lambda kv: kv[1].degree, reverse=True
        )[:top]]

    def summary(self) -> str:
        n = len(self.airports)
        e = len(self.routes)
        top = self.hubs_by_degree(6)
        return (f"{n} airports, {e} directed routes; "
                f"top hubs: {', '.join(top)}")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _f(x: str) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_network(
    top_airports: int = 70,
    data_dir: Path = DATA_DIR,
) -> Network:
    """Build a scoped real network: the `top_airports` busiest European airports
    (European countries, trimmed to a continental bounding box) plus every real
    route between them.
    """
    airports: Dict[str, Airport] = {}
    with open(data_dir / "airports.dat", newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 8:
                continue
            _id, name, city, ctry, iata, _icao, lat, lon = row[:8]
            if ctry not in EUROPE_COUNTRIES:
                continue
            if not iata or iata == "\\N" or len(iata) != 3:
                continue
            latf, lonf = _f(lat), _f(lon)
            if latf is None or lonf is None:
                continue
            if not (
                EUROPE_LON[0] <= lonf <= EUROPE_LON[1]
                and EUROPE_LAT[0] <= latf <= EUROPE_LAT[1]
            ):
                continue
            tz = _f(row[9]) if len(row) > 9 else None
            airports[iata] = Airport(iata, name, city, latf, lonf,
                                     tz if tz is not None else 0.0)

    # Directed route multiplicity -> we only need existence + a degree signal.
    route_weight: Dict[Tuple[str, str], int] = defaultdict(int)
    with open(data_dir / "routes.dat", newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 5:
                continue
            src, dst = row[2], row[4]
            if src in airports and dst in airports and src != dst:
                route_weight[(src, dst)] += 1

    # Rank airports by real connectivity (number of distinct routes touching them).
    touch: Dict[str, int] = defaultdict(int)
    for (s, d), w in route_weight.items():
        touch[s] += w
        touch[d] += w
    keep = set(sorted(touch, key=lambda a: touch[a], reverse=True)[:top_airports])

    airports = {a: ap for a, ap in airports.items() if a in keep}
    routes: Set[Tuple[str, str]] = set()
    for (s, d) in route_weight:
        if s in airports and d in airports:
            routes.add((s, d))
            airports[s].out_neighbors.add(d)
            airports[d].in_neighbors.add(s)

    # Drop any airport left with no in-scope routes (keeps the graph connected-ish).
    airports = {a: ap for a, ap in airports.items() if ap.degree > 0}
    routes = {(s, d) for (s, d) in routes if s in airports and d in airports}

    return Network(airports=airports, routes=routes)
