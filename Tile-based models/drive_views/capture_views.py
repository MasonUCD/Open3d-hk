"""Record four driver-seat views through a tile's bend at 60 fps.

The camera sits at the driver's eye position (right-hand drive: 0.35 m right of
the vehicle centreline, 1.50 m above the road) and records four fixed headings
relative to the car:

  01 front   heading +   0 deg, pitch -4 deg
  02 rear    heading + 180 deg, pitch -4 deg
  03 left    heading -  65 deg, pitch -8 deg
  04 right   heading +  65 deg, pitch -8 deg

The camera geometry is identical for every tile; only the route changes.

    python capture_views.py --tile 11-NW-19B
    python capture_views.py --tile 11-NW-19B --probe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from pyproj import Transformer

from tile import TILE_ROOT, load_tile

sys.path.insert(0, str(TILE_ROOT))
from drone_capture.capture_drone import ensure_server, launch_browser  # noqa: E402

TO_WGS = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)
STEP = 0.5
LEAD_M = 18.0
SPEED = 8.0
FPS = 60
WIDTH = 1920
HEIGHT = 1080
SSE = 2
EYE_HEIGHT = 1.50
DRIVER_RIGHT_OFFSET = 0.35

VIEWS = [
    ("01_front.mp4", "front", 0.0, -4.0),
    ("02_rear.mp4", "rear", 180.0, -4.0),
    ("03_left.mp4", "left", -65.0, -8.0),
    ("04_right.mp4", "right", 65.0, -8.0),
]


def frame_index(s: float, start_s: float, count: int) -> int:
    return int(max(0, min(count - 1, round((s - start_s) / STEP))))


def open_page(page, tile, args):
    rel = "/" + quote(f"Tile-based models/drive_views/capture_views.html")
    url = f"http://127.0.0.1:{args.port}{rel}?tile={quote(tile.name)}&v={int(time.time())}"
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("window.__ready===true || window.__error", timeout=90000)
    if page.evaluate("window.__error || null"):
        raise RuntimeError(page.evaluate("window.__error"))
    page.evaluate(f"window.__setSse({args.sse})")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-SW-8D")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--views", default="", help="comma-separated view keys")
    parser.add_argument("--sse", type=int, default=SSE)
    parser.add_argument("--probe", action="store_true",
                        help="render start/apex/end stills per view and exit")
    args = parser.parse_args()

    tile = load_tile(args.tile)
    route_path = tile.data_dir / "drive_route.json"
    if not route_path.exists():
        raise RuntimeError(f"missing route: {route_path}; run build_route.py")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    pts = route["points"]
    n = len(pts)
    route_start = float(pts[0]["s"])
    route_end = float(pts[-1]["s"])
    route_len = route_end - route_start
    start_s = route_start + LEAD_M
    end_s = max(start_s + 1.0, route_end - LEAD_M)
    frames = int(round((end_s - start_s) / SPEED * FPS))
    if args.max_frames:
        frames = min(frames, args.max_frames)
    apex = route["apex"]
    apex_s = apex.get("s")
    if apex_s is None and "east" in apex and "north" in apex:
        d2 = [
            (float(p["east"]) - float(apex["east"])) ** 2
            + (float(p["north"]) - float(apex["north"])) ** 2
            for p in pts
        ]
        apex_s = float(pts[int(np.argmin(d2))]["s"])
    if apex_s is None:
        apex_s = start_s
    elif float(apex_s) < route_start:
        apex_s = float(apex_s) + route_start
    apex_s = float(apex_s)
    apex_frame = int(round((apex_s - start_s) / (end_s - start_s) * (frames - 1)))

    out_dir = tile.out_dir
    original = out_dir / "original"
    meta = out_dir / "metadata"
    original.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)

    requested = {v.strip() for v in args.views.split(",") if v.strip()}
    views = [v for v in VIEWS if not requested or v[1] in requested]

    server = ensure_server("127.0.0.1", args.port, tile.dir)
    summary = []
    try:
        with sync_playwright() as p:
            browser, engine = launch_browser(p)
            context = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1
            )
            page = context.new_page()
            errors = open_page(page, tile, args)
            print(
                f"renderer: {engine} | tile {tile.name} | road {route['road']} | "
                f"route {route_len:.0f} m | {frames} frames per view at {FPS} fps",
                flush=True,
            )

            offsets = []
            for pt in pts[::10]:
                h = page.evaluate(
                    "([lon, lat]) => window.__clampHeight(lon, lat)",
                    [pt["lon"], pt["lat"]],
                )
                if h is not None:
                    offsets.append(float(h) - float(pt["z_hkpd"]))
            zoff = float(np.median(offsets)) if offsets else 0.0
            print(f"tile/point-cloud vertical offset: {zoff:.3f} m", flush=True)

            ground = np.array([p["z_hkpd"] for p in pts], dtype=np.float64) + zoff
            driver_lon = np.empty(n)
            driver_lat = np.empty(n)
            for i, p in enumerate(pts):
                h = np.radians(p["heading"])
                east = p["east"] + np.cos(h) * DRIVER_RIGHT_OFFSET
                north = p["north"] - np.sin(h) * DRIVER_RIGHT_OFFSET
                lon, lat = TO_WGS.transform(east, north)
                driver_lon[i] = lon
                driver_lat[i] = lat

            def apply_pose(i: int, yaw_offset: float, pitch: float):
                heading = float(pts[i]["heading"]) + yaw_offset
                page.evaluate(
                    "([lon, lat, h, hd, pd]) => window.__setView(lon, lat, h, hd, pd, 0)",
                    [
                        float(driver_lon[i]),
                        float(driver_lat[i]),
                        float(ground[i]) + EYE_HEIGHT,
                        heading,
                        pitch,
                    ],
                )
                page.evaluate("window.__nextFrame()")
                if not page.evaluate("window.__tileset.tilesLoaded"):
                    page.evaluate("window.__waitTiles(15000)")
                page.evaluate("window.__nextFrame()")
                time.sleep(0.03)

            if args.probe:
                probe_dir = out_dir / "probe"
                probe_dir.mkdir(parents=True, exist_ok=True)
                stops = [
                    ("start", frame_index(start_s, route_start, n)),
                    ("apex", frame_index(apex_s, route_start, n)),
                    ("end", frame_index(end_s, route_start, n)),
                ]
                for name, key, yaw, pitch in views:
                    for label, index in stops:
                        apply_pose(index, yaw, pitch)
                        data = page.screenshot(type="jpeg", quality=92)
                        image = cv2.imdecode(
                            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR
                        )
                        path = probe_dir / f"{name[:-4]}_{label}.jpg"
                        cv2.imwrite(str(path), image)
                        print(path, flush=True)
                browser.close()
                return 0

            for name, key, yaw, pitch in views:
                path = original / name
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"could not open video writer: {path}")

                print(f"\n[{key}] warming up", flush=True)
                warm = max(1, frames // 25)
                for frame in range(0, frames, warm):
                    s = start_s + (end_s - start_s) * frame / max(frames - 1, 1)
                    apply_pose(frame_index(s, route_start, n), yaw, pitch)

                print(f"[{key}] recording {frames} frames", flush=True)
                started = time.time()
                try:
                    for frame in range(frames):
                        s = start_s + (end_s - start_s) * frame / max(frames - 1, 1)
                        i = frame_index(s, route_start, n)
                        apply_pose(i, yaw, pitch)
                        data = page.screenshot(type="jpeg", quality=95)
                        image = cv2.imdecode(
                            np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR
                        )
                        if image is None:
                            raise RuntimeError("failed to decode frame")
                        writer.write(image)
                        if frame == apex_frame:
                            cv2.imwrite(str(meta / f"{name[:-4]}_apex.jpg"), image)
                        if frame and frame % 120 == 0:
                            elapsed = time.time() - started
                            rate = frame / max(elapsed, 1e-6)
                            print(
                                f"  {frame}/{frames}  {rate:.1f} fps  "
                                f"eta {(frames - frame) / max(rate, 1e-6):.0f} s",
                                flush=True,
                            )
                finally:
                    writer.release()
                elapsed = time.time() - started
                size_mb = path.stat().st_size / 1e6
                print(f"[{key}] done: {size_mb:.1f} MB in {elapsed:.0f} s", flush=True)
                summary.append(
                    {
                        "file": f"original/{name}",
                        "view": key,
                        "yaw_offset_deg": yaw,
                        "pitch_deg": pitch,
                        "frames": frames,
                        "fps": FPS,
                        "width": WIDTH,
                        "height": HEIGHT,
                        "size_mb": round(size_mb, 1),
                        "render_seconds": round(elapsed, 1),
                    }
                )

            if errors:
                print("page errors:", errors[:5], flush=True)
            browser.close()
    finally:
        if server is not None:
            server.terminate()

    report_path = meta / "capture_report.json"
    existing: dict[str, dict] = {}
    if report_path.exists():
        try:
            old = json.loads(report_path.read_text(encoding="utf-8"))
            existing = {item["file"]: item for item in old.get("originals", [])}
        except (OSError, ValueError, KeyError):
            existing = {}
    for item in summary:
        existing[item["file"]] = item
    report_path.write_text(
        json.dumps(
            {
                "tile": tile.name,
                "road": route["road"],
                "apex_east": route["apex"]["east"],
                "apex_north": route["apex"]["north"],
                "radius_m": route["apex"]["radius_m"],
                "camera": {
                    "mount": "driver seat, right-hand drive",
                    "right_offset_m": DRIVER_RIGHT_OFFSET,
                    "eye_height_m": EYE_HEIGHT,
                    "front_rear_pitch_deg": -4.0,
                    "side_yaw_deg": 65.0,
                    "side_pitch_deg": -8.0,
                    "fov_deg": 60.0,
                    "fov_axis": "horizontal",
                    "vertical_offset_m": zoff,
                },
                "vertical_offset_m": zoff,
                "drive_start_s": start_s,
                "drive_end_s": end_s,
                "speed_mps": SPEED,
                "fps": FPS,
                "originals": [existing[k] for k in sorted(existing)],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("\ncapture report:", report_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
