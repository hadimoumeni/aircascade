"""Build a compact Europe coastline outline for the visualization backdrop.

Reads a Natural Earth coastline GeoJSON, clips it to a Europe bounding box,
simplifies each polyline with Douglas-Peucker, rounds coordinates, and writes
data/europe_coast.json as a list of [lon,lat] polylines. This is drawn behind
the airport network in the same projection so it lines up with the airports.

    python scripts/build_coast.py [path-to-coastline.geojson]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "europe_coast.json"

# clip a little wider than the map frame so edges are covered
BBOX = (-14.0, 33.0, 34.0, 65.0)   # lon_min, lat_min, lon_max, lat_max
EPS = 0.05                          # DP tolerance in degrees (~5 km)


def in_bbox(lon: float, lat: float) -> bool:
    return BBOX[0] <= lon <= BBOX[2] and BBOX[1] <= lat <= BBOX[3]


def perp(p, a, b) -> float:
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def douglas_peucker(pts, eps):
    if len(pts) < 3:
        return pts
    dmax, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        d = perp(pts[i], pts[0], pts[-1])
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        return douglas_peucker(pts[:idx + 1], eps)[:-1] + douglas_peucker(pts[idx:], eps)
    return [pts[0], pts[-1]]


def geom_lines(geom):
    t = geom["type"]
    c = geom["coordinates"]
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return c
    return []


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/coast_50m.geojson")
    gj = json.loads(src.read_text())

    runs = []
    for feat in gj["features"]:
        for line in geom_lines(feat["geometry"]):
            cur = []
            for lon, lat in line:
                if in_bbox(lon, lat):
                    cur.append((lon, lat))
                else:
                    if len(cur) >= 2:
                        runs.append(cur)
                    cur = []
            if len(cur) >= 2:
                runs.append(cur)

    out = []
    for run in runs:
        s = douglas_peucker(run, EPS)
        s = [[round(lon, 2), round(lat, 2)] for lon, lat in s]
        if len(s) >= 2:
            out.append(s)

    OUT.write_text(json.dumps(out, separators=(",", ":")))
    pts = sum(len(s) for s in out)
    print(f"{len(out)} polylines, {pts} points, {OUT.stat().st_size/1024:.0f} KB -> {OUT}")


if __name__ == "__main__":
    main()
