"""Build a drive route through the best bend of any downloaded tile.

The OSM roads are chained from the selected bend outwards until the route has
~85 m on each side of the apex, then clipped to the tile. The driving surface
height is sampled from that tile's labelled point cloud.

    python build_route.py --tile 11-NW-19B
    python build_route.py --tile 11-SW-8D --way-id 42192752
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from tile import TILE_ROOT, load_tile

sys.path.insert(0, str(TILE_ROOT))

STEP = 0.5
FPS = 60
HALF_LENGTH = 85.0
MIN_SIDE = 50.0
CHAIN_BUDGET = 260.0
JOIN_TOLERANCE_M = 4.0
TILE_INSET_M = 5.0
TO_HK = Transformer.from_crs("EPSG:4326", "EPSG:2326", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else np.zeros(2)


def dedupe(points: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return points[np.r_[True, seg > 1e-6]]


def resample(points: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = seg > 1e-9
    pts = points[np.r_[True, keep]]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    ss = np.arange(0.0, s[-1], step)
    return np.column_stack(
        [np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])]
    )


def smooth(points: np.ndarray, window: int = 11) -> np.ndarray:
    return np.column_stack(
        [
            uniform_filter1d(points[:, 0], window, mode="nearest"),
            uniform_filter1d(points[:, 1], window, mode="nearest"),
        ]
    )


def curvature(points: np.ndarray, step: float) -> np.ndarray:
    ss = np.arange(len(points)) * step
    dx = np.gradient(points[:, 0], ss)
    dy = np.gradient(points[:, 1], ss)
    ddx = np.gradient(dx, ss)
    ddy = np.gradient(dy, ss)
    denom = (dx * dx + dy * dy) ** 1.5
    k = np.where(denom > 1e-9, (dx * ddy - dy * ddx) / denom, 0.0)
    k[:8] = 0.0
    k[-8:] = 0.0
    return k


def load_ways(tile) -> dict[int, dict]:
    data = json.loads((tile.data_dir / "osm_roads.json").read_text(encoding="utf-8"))
    ways: dict[int, dict] = {}
    for way in data["elements"]:
        geom = way.get("geometry") or []
        if len(geom) < 2:
            continue
        lon = np.array([g["lon"] for g in geom])
        lat = np.array([g["lat"] for g in geom])
        east, north = TO_HK.transform(lon, lat)
        pts = dedupe(np.column_stack([east, north]))
        if len(pts) < 2:
            continue
        tags = way.get("tags", {})
        ways[way["id"]] = {
            "pts": pts,
            "name": tags.get("name", ""),
            "highway": tags.get("highway", ""),
            "oneway": tags.get("oneway", ""),
        }
    return ways


def leave_direction(points: np.ndarray, at_start: bool, span: int = 12) -> np.ndarray:
    span = min(span, len(points) - 1)
    if at_start:
        return unit(points[span] - points[0])
    return unit(points[-1] - points[-1 - span])


def pick_next(
    ways: dict[int, dict],
    visited: set[int],
    point: np.ndarray,
    direction: np.ndarray,
    name: str,
) -> tuple[int, np.ndarray, int] | None:
    best: tuple[float, int, np.ndarray] | None = None
    for way_id, way in ways.items():
        if way_id in visited:
            continue
        pts = way["pts"]
        for at_start in (True, False):
            end = pts[0] if at_start else pts[-1]
            if np.linalg.norm(end - point) > JOIN_TOLERANCE_M:
                continue
            travel = leave_direction(pts, at_start)
            align = float(np.dot(travel, direction))
            if align < 0.15:
                continue
            score = align
            if way["name"] and way["name"] == name:
                score += 0.35
            if way["highway"] == "service":
                score -= 0.20
            if best is None or score > best[0]:
                oriented = pts if at_start else pts[::-1]
                best = (score, way_id, oriented)
    if best is None:
        return None
    _, way_id, oriented = best
    return way_id, oriented, 0


def path_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def extend(ways, visited, points, budget, name):
    """Walk away from ``points`` following connected OSM ways."""
    total = path_length(points)
    while total < budget:
        direction = leave_direction(points, at_start=False)
        match = pick_next(ways, visited, points[-1], direction, name)
        if match is None:
            break
        way_id, oriented, _ = match
        visited.add(way_id)
        points = dedupe(np.vstack([points, oriented]))
        total = path_length(points)
    return points


def extend_back(ways, visited, points, budget, name):
    """Walk backwards from ``points[0]``; returns blocks in route order."""
    blocks: list[np.ndarray] = []
    far = points[0]
    total = path_length(points)
    back_direction = -leave_direction(points, at_start=True)
    while total < budget:
        match = pick_next(ways, visited, far, back_direction, name)
        if match is None:
            break
        way_id, oriented, _ = match
        visited.add(way_id)
        blocks.insert(0, oriented[-1:0:-1])
        total += path_length(oriented)
        far = oriented[-1]
        back_direction = -leave_direction(oriented, at_start=False)
    return blocks


def build_chain(ways: dict[int, dict], way_id: int, name: str) -> np.ndarray:
    visited = {way_id}
    points = dedupe(ways[way_id]["pts"].copy())
    points = extend(ways, visited, points, CHAIN_BUDGET, name)
    blocks = extend_back(ways, visited, points, CHAIN_BUDGET, name)
    if blocks:
        points = dedupe(np.vstack(blocks + [points]))
    return points


def read_cloud(tile, bounds):
    from labelled_pointcloud.render import _read_ply_header

    west, south, east, north = bounds
    with open(tile.cloud, "rb") as stream:
        count, dtype = _read_ply_header(stream)
        data = np.fromfile(stream, dtype=dtype, count=count)
    mask = (
        (data["x"] > west)
        & (data["x"] < east)
        & (data["y"] > south)
        & (data["y"] < north)
    )
    xyz = np.column_stack([data["x"][mask], data["y"][mask], data["z"][mask]])
    sem = data["semantic_id"][mask]
    src = data["source"][mask]
    nz = data["nz"][mask]
    keep = (sem != 0) & (src != 5)
    return xyz[keep], nz[keep]


def sample_ground(xyz: np.ndarray, nz: np.ndarray, points: np.ndarray) -> np.ndarray:
    tree = cKDTree(xyz[:, :2])
    z = np.full(len(points), np.nan)
    for i, (east, north) in enumerate(points):
        idx = tree.query_ball_point([east, north], r=7.0)
        if not idx:
            idx = tree.query_ball_point([east, north], r=14.0)
        if not idx:
            continue
        idx = np.asarray(idx)
        values = xyz[idx, 2]
        flat = nz[idx] > 0.35
        if flat.sum() >= 4:
            values = values[flat]
        z[i] = np.percentile(values, 12.0)
    good = np.isfinite(z)
    if good.sum() > 4:
        z = np.interp(np.arange(len(z)), np.where(good)[0], z[good])
        z = uniform_filter1d(z, 7, mode="nearest")
    return z


def choose_route(ways, candidate, bounds):
    chain = build_chain(ways, candidate["id"], candidate["name"])
    base = smooth(resample(chain, STEP), 11)
    k = curvature(base, STEP)
    avg = uniform_filter1d(np.abs(k), 41, mode="nearest")
    ss = np.arange(len(base)) * STEP
    west, south, east, north = bounds
    inside = (
        (base[:, 0] > west + TILE_INSET_M)
        & (base[:, 0] < east - TILE_INSET_M)
        & (base[:, 1] > south + TILE_INSET_M)
        & (base[:, 1] < north - TILE_INSET_M)
    )
    usable = inside & (ss >= MIN_SIDE) & (ss <= ss[-1] - MIN_SIDE)
    if not usable.any():
        return None
    apex_i = int(np.argmax(np.where(usable, avg, -1.0)))
    if avg[apex_i] < 1.0 / 120.0:
        return None
    apex_s = float(ss[apex_i])

    # Keep the contiguous inside-tile run that contains the apex.
    i0 = apex_i
    while i0 > 0 and inside[i0 - 1]:
        i0 -= 1
    i1 = apex_i
    while i1 < len(inside) - 1 and inside[i1 + 1]:
        i1 += 1

    start_s = max(float(ss[i0]), apex_s - HALF_LENGTH)
    end_s = min(float(ss[i1]), apex_s + HALF_LENGTH)
    if apex_s - start_s < MIN_SIDE or end_s - apex_s < MIN_SIDE:
        return None

    n = int(round((end_s - start_s) / STEP)) + 1
    drive_s = np.linspace(start_s, end_s, n)
    drive = np.column_stack(
        [
            np.interp(drive_s, ss, base[:, 0]),
            np.interp(drive_s, ss, base[:, 1]),
        ]
    )
    heading = np.degrees(
        np.unwrap(np.arctan2(np.gradient(drive[:, 0]), np.gradient(drive[:, 1])))
    )
    heading = uniform_filter1d(heading, 9, mode="nearest")
    apex_local = int(np.argmin(np.abs(drive_s - apex_s)))
    return {
        "drive": drive,
        "drive_s": drive_s,
        "heading": heading,
        "apex_local": apex_local,
        "apex_s": apex_s,
        "radius": float(1.0 / max(avg[apex_i], 1e-9)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-SW-8D")
    parser.add_argument("--way-id", type=int, default=0, help="force the bend way")
    parser.add_argument("--name", default="", help="label the road in the report")
    args = parser.parse_args()

    tile = load_tile(args.tile)
    candidates = json.loads(
        (tile.data_dir / "curve_candidates.json").read_text(encoding="utf-8")
    )
    if not candidates:
        raise RuntimeError("no bend candidates; run find_curve.py first")
    if args.way_id:
        candidates = [c for c in candidates if c["id"] == args.way_id]
        if not candidates:
            candidates = [
                {"id": args.way_id, "name": args.name, "sustained_radius_m": None}
            ]

    ways = load_ways(tile)
    chosen = None
    for candidate in candidates:
        if candidate["id"] not in ways:
            continue
        route = choose_route(ways, candidate, tile.bounds)
        if route is None:
            print(f'skip way {candidate["id"]} {candidate.get("name", "")}: '
                  "not enough room for a 50 m approach on both sides")
            continue
        chosen = (candidate, route)
        break
    if chosen is None:
        raise RuntimeError("no candidate yields a workable bend route")

    candidate, route = chosen
    drive = route["drive"]
    apex_local = route["apex_local"]
    pad = 30.0
    cloud_bounds = (
        float(drive[:, 0].min()) - pad,
        float(drive[:, 1].min()) - pad,
        float(drive[:, 0].max()) + pad,
        float(drive[:, 1].max()) + pad,
    )
    xyz, nz = read_cloud(tile, cloud_bounds)
    print(f"way {candidate['id']} {candidate.get('name', '')}: cloud points "
          f"{len(xyz)}")
    ground = sample_ground(xyz, nz, drive)

    road = args.name or candidate.get("name", "") or "OSM bend"

    route_json = {
        "tile": tile.name,
        "road": road,
        "radius_m": round(route["radius"], 2),
        "crs": "EPSG:2326",
        "step_m": STEP,
        "speed_mps": 8.0,
        "fps": FPS,
        "apex": {
            "index": apex_local,
            "s": round(float(route["drive_s"][apex_local]), 3),
            "east": round(float(drive[apex_local, 0]), 4),
            "north": round(float(drive[apex_local, 1]), 4),
            "z_hkpd": round(float(ground[apex_local]), 4),
            "radius_m": round(route["radius"], 2),
            "heading": round(float(route["heading"][apex_local]), 4),
        },
        "points": [
            {
                "s": round(float(s), 3),
                "east": round(float(e), 4),
                "north": round(float(nn), 4),
                "z_hkpd": round(float(g), 4),
                "heading": round(float(hd), 4),
                "lon": round(float(TO_WGS.transform(e, nn)[0]), 9),
                "lat": round(float(TO_WGS.transform(e, nn)[1]), 9),
            }
            for s, e, nn, g, hd in zip(
                route["drive_s"], drive[:, 0], drive[:, 1], ground,
                route["heading"]
            )
        ],
    }
    out = tile.data_dir / "drive_route.json"
    out.write_text(json.dumps(route_json, indent=1), encoding="utf-8")
    np.savez_compressed(
        tile.data_dir / "drive_route.npz",
        east=drive[:, 0],
        north=drive[:, 1],
        z=ground,
        heading=route["heading"],
        s=route["drive_s"],
    )
    length = float(route["drive_s"][-1] - route["drive_s"][0])
    print(
        f'route {length:.1f} m, {len(drive)} samples, road {road}, '
        f'apex R={route["radius"]:.1f} m at E {drive[apex_local, 0]:.1f} '
        f'N {drive[apex_local, 1]:.1f}, ground '
        f"{np.nanmin(ground):.2f}..{np.nanmax(ground):.2f} m HKPD"
    )
    print("route json:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
