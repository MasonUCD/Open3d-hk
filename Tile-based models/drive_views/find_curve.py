"""Find a pronounced drivable bend inside a downloaded tile using OSM.

OSM only supplies public-road centrelines; all rendered geometry and textures
come from the tile's 3D Tiles. The search area, cache and output are derived
from the tile name, so this runs unchanged on 11-SW-8D, 11-NW-19B or any other
block.

    python find_curve.py --tile 11-NW-19B
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import uniform_filter1d

from tile import load_tile

HIGHWAYS = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)
QUERY_MARGIN_M = 220.0
STEP = 0.5
TO_HK = Transformer.from_crs("EPSG:4326", "EPSG:2326", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)


def query_bbox(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    west, south, east, north = bounds
    west -= QUERY_MARGIN_M
    south -= QUERY_MARGIN_M
    east += QUERY_MARGIN_M
    north += QUERY_MARGIN_M
    corners = TO_WGS.transform(
        [west, east, west, east], [south, south, north, north]
    )
    lons, lats = corners
    return (min(lats), min(lons), max(lats), max(lons))


def fetch(tile, refresh: bool = False) -> dict:
    cache = tile.data_dir / "osm_roads.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    south, west, north, east = query_bbox(tile.bounds)
    query = (
        "[out:json][timeout:90];"
        f'way["highway"~"{HIGHWAYS}"]({south},{west},{north},{east});'
        "out geom tags;"
    )
    payload = ("data=" + urllib.parse.quote(query)).encode()
    last_error = None
    for endpoint in (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
    ):
        try:
            request = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"User-Agent": "kilo-map-drive-view/2.0"},
            )
            data = json.loads(urllib.request.urlopen(request, timeout=180).read())
            cache.write_text(json.dumps(data), encoding="utf-8")
            print(f"OSM ways: {len(data['elements'])} (bbox {south:.5f},{west:.5f}.."
                  f"{north:.5f},{east:.5f})")
            return data
        except Exception as error:  # noqa: BLE001 - try the next mirror
            last_error = error
            print(f"Overpass {endpoint} failed: {error}")
    raise RuntimeError(f"all Overpass mirrors failed: {last_error}")


def resample(points: np.ndarray, step: float = STEP) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = seg > 1e-9
    pts = points[np.r_[True, keep]]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    ss = np.arange(0.0, s[-1], step)
    x = np.interp(ss, s, pts[:, 0])
    y = np.interp(ss, s, pts[:, 1])
    return np.column_stack([x, y]), ss


def curvature(points: np.ndarray, step: float = STEP) -> np.ndarray:
    x = uniform_filter1d(points[:, 0], 9, mode="nearest")
    y = uniform_filter1d(points[:, 1], 9, mode="nearest")
    ss = np.arange(len(points)) * step
    dx = np.gradient(x, ss)
    dy = np.gradient(y, ss)
    ddx = np.gradient(dx, ss)
    ddy = np.gradient(dy, ss)
    denom = (dx * dx + dy * dy) ** 1.5
    k = np.where(denom > 1e-9, (dx * ddy - dy * ddx) / denom, 0.0)
    k[:8] = 0.0
    k[-8:] = 0.0
    return k


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-SW-8D")
    parser.add_argument("--refresh", action="store_true", help="refetch OSM cache")
    args = parser.parse_args()

    tile = load_tile(args.tile)
    west, south, east, north = tile.bounds
    data = fetch(tile, args.refresh)

    candidates = []
    for way in data["elements"]:
        tags = way.get("tags", {})
        geom = way.get("geometry") or []
        if len(geom) < 3:
            continue
        lon = np.array([g["lon"] for g in geom])
        lat = np.array([g["lat"] for g in geom])
        px, py = TO_HK.transform(lon, lat)
        pts = np.column_stack([px, py])
        if pts[:, 0].max() < west or pts[:, 0].min() > east:
            continue
        if pts[:, 1].max() < south or pts[:, 1].min() > north:
            continue
        inside = (
            (pts[:, 0] >= west + 8)
            & (pts[:, 0] <= east - 8)
            & (pts[:, 1] >= south + 8)
            & (pts[:, 1] <= north - 8)
        )
        runs, start = [], None
        for i, ok in enumerate(inside):
            if ok and start is None:
                start = i
            elif not ok and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, len(inside)))
        if not runs:
            continue
        a, b = max(runs, key=lambda ab: ab[1] - ab[0])
        if b - a < 3:
            continue
        sub, ss = resample(pts[a:b], STEP)
        if ss[-1] < 45.0:
            continue
        k = curvature(sub, STEP)
        window = 81
        avg = uniform_filter1d(np.abs(k), window, mode="nearest")
        peak = float(np.abs(k).max())
        sustained = float(avg.max())
        if sustained < 1 / 90.0 or peak < 1 / 55.0:
            continue
        candidates.append(
            {
                "id": way["id"],
                "name": tags.get("name", ""),
                "highway": tags.get("highway", ""),
                "oneway": tags.get("oneway", ""),
                "length_in_tile_m": round(float(ss[-1]), 1),
                "sustained_radius_m": round(1.0 / max(sustained, 1e-9), 1),
                "peak_radius_m": round(1.0 / max(peak, 1e-9), 1),
                "points": sub.tolist(),
            }
        )

    def score(item: dict) -> float:
        radius = item["sustained_radius_m"]
        penalty = 0.0 if item["highway"] not in ("service", "motorway") else 12.0
        return abs(radius - 32.0) + penalty - 0.02 * item["length_in_tile_m"]

    candidates.sort(key=score)
    out = tile.data_dir / "curve_candidates.json"
    out.write_text(json.dumps(candidates[:20], indent=1), encoding="utf-8")

    print(f"tile {tile.name} bounds E {west:.1f}..{east:.1f}  N {south:.1f}..{north:.1f}")
    print(f"candidates: {len(candidates)}  -> {out}")
    for rank, c in enumerate(candidates[:15]):
        print(
            f'{rank:2d} {c["id"]:>10} {c["name"][:34]:34} {c["highway"]:12} '
            f'len {c["length_in_tile_m"]:6.1f} sustR {c["sustained_radius_m"]:6.1f} '
            f'peakR {c["peak_radius_m"]:6.1f} oneway={c["oneway"]}'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
