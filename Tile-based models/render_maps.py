"""Render a white-model depth map plus semantic and instance segmentation maps
from the labelled point cloud extracted from the Tile-based models sheet.

Example:
    python "Tile-based models/render_maps.py"
    python "Tile-based models/render_maps.py" --pixel 0.25 --fill-px 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from labelled_pointcloud.render import render_points_maps

DEFAULT_POINTS = r"Tile-based models\download\11-SW-8D_pointcloud\points.ply"
DEFAULT_OUT = r"Tile-based models\download\11-SW-8D_maps"


def _parse_crop(text: str):
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be minx,miny,maxx,maxy")
    return [float(p) for p in parts]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", default=None, help="sheet code, e.g. 11-NW-19B; derives default paths")
    parser.add_argument("--points", default=None, help="labelled points.ply")
    parser.add_argument("--out", default=None, help="output folder")
    parser.add_argument("--pixel", type=float, default=0.5, help="ground pixel size in metres")
    parser.add_argument("--fill-px", type=float, default=2.0, help="hole fill radius in pixels")
    parser.add_argument("--crop", type=_parse_crop, default=None, help="minx,miny,maxx,maxy in EPSG:2326")
    parser.add_argument("--max-pixels", type=int, default=60_000_000)
    args = parser.parse_args(argv)

    if args.points is None:
        args.points = (
            rf"Tile-based models\download\{args.sheet}_pointcloud\points.ply"
            if args.sheet else DEFAULT_POINTS
        )
    if args.out is None:
        args.out = (
            rf"Tile-based models\download\{args.sheet}_maps"
            if args.sheet else DEFAULT_OUT
        )

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    points = args.points if os.path.isabs(args.points) else os.path.join(base, args.points)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(base, args.out)
    if not os.path.exists(points):
        print(f"points file not found: {points}", file=sys.stderr)
        return 2

    t0 = time.time()
    print(f"reading {points} ...", flush=True)
    result = render_points_maps(
        points,
        out_dir,
        pixel=args.pixel,
        fill_px=args.fill_px,
        crop=args.crop,
        max_pixels=args.max_pixels,
        sheet=args.sheet,
    )
    report = result["report"]
    print("\n=== summary ===")
    print(json.dumps({
        "points": report["point_count"],
        "grid": f"{result['meta']['width']} x {result['meta']['height']} px @ {args.pixel} m",
        "coverage_before_fill": round(report["coverage_before_fill"], 4),
        "coverage_after_fill": round(report["coverage_after_fill"], 4),
        "depth_m": [round(report["depth_min_m"], 2), round(report["depth_max_m"], 2)],
        "classes_px": {
            name: report["class_pixels"][name]["pixels"]
            for name in report["class_pixels"]
            if report["class_pixels"][name]["pixels"] > 0
        },
        "instances_rendered": report["instances_rendered"],
        "out": out_dir,
        "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
