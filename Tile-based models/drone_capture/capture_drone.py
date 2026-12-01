"""Drone-style grid photogrammetry capture for a Map 3D Tiles block.

This is the generic version of the 11-SW-8D ``drone_capture`` workflow. It
reuses the same local Cesium scene, serpentine survey route, coverage-margin
checks, nadir grid photos, multi-heading oblique photos and nadir video, but
derives every tile-specific value from the block itself:

* the block centre and ENU frame come from ``3dtiles/tileset.json``;
* the flyable coverage mask comes from a nadir overview render at 2500 m;
* the serpentine passes are fitted to the coverage mask's largest valid region
  (no hard-coded pass coordinates);
* the oblique shots are kept only when their ground footprint stays inside the
  coverage mask with a margin.

Run ``--block 11-NW-19B --mode all`` for a new block, or
``--block 11-SW-8D`` to reproduce the original tile.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)

DEFAULT_BLOCK = "11-SW-8D"
ALTITUDE_M = 400.4
HFOV_DEG = 60.0
PHOTO_WIDTH = 1920
PHOTO_HEIGHT = 1080
PHOTO_STEP_M = 60.0
PASS_SPACING_M = 53.0
NADIR_MARGIN_M = 5.0
OBLIQUE_MARGIN_M = 12.0
OBLIQUE_PITCHES = (-65.0, -72.0, -80.0)
OBLIQUE_HEADINGS = (0.0, 90.0, 180.0, 270.0)
VIDEO_FPS = 24
VIDEO_SPEED_MPS = 40.0
COVERAGE_ALT_M = 2500.0
COVERAGE_SIZE = 2048
ROUTE_SAMPLE_M = 5.0

TILE_ROOT = Path(__file__).resolve().parents[1]


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    lon = math.atan2(y, x)
    r = math.hypot(x, y)
    lat = math.atan2(z, r * (1 - WGS84_E2))
    for _ in range(12):
        n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat) ** 2)
        h = r / math.cos(lat) - n
        lat = math.atan2(z, r * (1 - WGS84_E2 * n / (n + h)))
    return math.degrees(lat), math.degrees(lon), h


def geodetic_to_ecef(lat: float, lon: float, h: float) -> tuple[float, float, float]:
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    n = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat_r) ** 2)
    return (
        (n + h) * math.cos(lat_r) * math.cos(lon_r),
        (n + h) * math.cos(lat_r) * math.sin(lon_r),
        (n * (1 - WGS84_E2) + h) * math.sin(lat_r),
    )


class LocalFrame:
    def __init__(self, lat: float, lon: float) -> None:
        self.lat = lat
        self.lon = lon
        self.origin = geodetic_to_ecef(lat, lon, 0.0)
        self.sin_lat = math.sin(math.radians(lat))
        self.cos_lat = math.cos(math.radians(lat))
        self.sin_lon = math.sin(math.radians(lon))
        self.cos_lon = math.cos(math.radians(lon))

    def to_enu(self, x: float, y: float, z: float) -> tuple[float, float]:
        dx = x - self.origin[0]
        dy = y - self.origin[1]
        dz = z - self.origin[2]
        east = -self.sin_lon * dx + self.cos_lon * dy
        north = (
            -self.sin_lat * self.cos_lon * dx
            - self.sin_lat * self.sin_lon * dy
            + self.cos_lat * dz
        )
        return east, north

    def to_lla(self, east: float, north: float, up: float = 0.0) -> tuple[float, float]:
        x, y, z = self.origin
        x += -self.sin_lon * east - self.sin_lat * self.cos_lon * north + self.cos_lat * self.cos_lon * up
        y += self.cos_lon * east - self.sin_lat * self.sin_lon * north + self.cos_lat * self.sin_lon * up
        z += self.cos_lat * north + self.sin_lat * up
        lat, lon, _ = ecef_to_geodetic(x, y, z)
        return lat, lon


def chaikin(points: list[tuple[float, float]], iterations: int = 3) -> list[tuple[float, float]]:
    for _ in range(iterations):
        smoothed = [points[0]]
        for a, b in zip(points, points[1:]):
            smoothed.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            smoothed.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        smoothed.append(points[-1])
        points = smoothed
    return points


def resample(points: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    cumulative: list[float] = []
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += math.dist(a, b)
        cumulative.append(total)
    if total == 0:
        return [points[0]]
    samples: list[tuple[float, float]] = []
    distance = 0.0
    while distance <= total:
        index = bisect.bisect_left(cumulative, distance)
        if index >= len(points) - 1:
            index = len(points) - 2
        previous = 0.0 if index == 0 else cumulative[index - 1]
        span = cumulative[index] - previous
        t = 0.0 if span <= 0 else (distance - previous) / span
        a, b = points[index], points[index + 1]
        samples.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        distance += step
    return samples


def footprint(
    east: float,
    north: float,
    height: float,
    heading_deg: float,
    pitch_deg: float,
    width: int,
    height_px: int,
) -> list[tuple[float, float]] | None:
    heading = math.radians(heading_deg)
    pitch = math.radians(pitch_deg)
    forward = (
        math.sin(heading) * math.cos(pitch),
        math.cos(heading) * math.cos(pitch),
        math.sin(pitch),
    )
    right = (math.cos(heading), -math.sin(heading), 0.0)
    up = (
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    )
    tan_x = math.tan(math.radians(HFOV_DEG) / 2)
    tan_y = tan_x / (width / height_px)
    points: list[tuple[float, float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            direction = (
                forward[0] + right[0] * tan_x * sx + up[0] * tan_y * sy,
                forward[1] + right[1] * tan_x * sx + up[1] * tan_y * sy,
                forward[2] + right[2] * tan_x * sx + up[2] * tan_y * sy,
            )
            if direction[2] >= -1e-6:
                return None
            t = -height / direction[2]
            points.append((east + t * direction[0], north + t * direction[1]))
    return points


class Block:
    """A Map 3D Tiles block, located from its root bounding volume."""

    def __init__(self, name: str, tileset_path: Path | None = None) -> None:
        self.name = name
        self.dir = TILE_ROOT / "download" / name
        self.tileset_path = tileset_path or self.dir / "3dtiles" / "tileset.json"
        data = json.loads(self.tileset_path.read_text(encoding="utf-8"))
        volume = data["root"]["boundingVolume"]
        if "box" in volume:
            centre = volume["box"][:3]
        elif "sphere" in volume:
            centre = volume["sphere"][:3]
        else:
            raise RuntimeError("root boundingVolume has neither box nor sphere")
        lat, lon, _ = ecef_to_geodetic(*centre)
        self.frame = LocalFrame(lat, lon)


def ensure_server(host: str, port: int, block_dir: Path | None = None) -> subprocess.Popen | None:
    block_dir = block_dir or TILE_ROOT / "download" / DEFAULT_BLOCK
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex((host, port)) == 0:
            return None
    serve = block_dir / "serve.py"
    process = subprocess.Popen(
        [sys.executable, str(serve), "--port", str(port)],
        cwd=str(serve.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 15
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return process
        time.sleep(0.25)
    raise RuntimeError("local tile server did not start")


def launch_browser(playwright):
    try:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        return browser, "msedge"
    except Exception:
        browser = playwright.chromium.launch(headless=True)
        return browser, "chromium"


class Capture:
    def __init__(
        self, page, block: Block, width: int, height: int, settle: float = 0.35
    ) -> None:
        self.page = page
        self.block = block
        self.width = width
        self.height = height
        self.settle = settle
        self.shots = 0

    def view(self, lat: float, lon: float, heading: float, pitch: float) -> None:
        self.page.evaluate(
            "([lon, lat, h, hd, pd]) => window.__setView(lon, lat, h, hd, pd, 0)",
            [lon, lat, ALTITUDE_M, heading, pitch],
        )
        self.page.evaluate("window.__nextFrame()")
        time.sleep(self.settle)
        if not self.page.evaluate("window.__tileset.tilesLoaded"):
            self.page.evaluate("window.__waitTiles(25000)")
        self.page.evaluate("window.__nextFrame()")
        time.sleep(0.05)

    def photo(self, path: Path, lat: float, lon: float, heading: float, pitch: float) -> None:
        self.view(lat, lon, heading, pitch)
        data = self.page.screenshot(type="jpeg", quality=92)
        path.write_bytes(data)
        self.shots += 1

    def frame(self) -> np.ndarray:
        data = self.page.screenshot(type="jpeg", quality=95)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("failed to decode frame")
        return image


class Coverage:
    """Block footprint mask rendered straight down from 2500 m."""

    def __init__(self, path: Path) -> None:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"missing coverage overview: {path}")
        mask = (mask > 8).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = ((labels == largest) * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
            mask = filled
        self.mask = mask
        self.height, self.width = mask.shape[:2]
        self.mpp = 2 * COVERAGE_ALT_M * math.tan(math.radians(HFOV_DEG) / 2) / self.width
        self.dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * self.mpp

    def pixel(self, east: float, north: float) -> tuple[float, float]:
        return east / self.mpp + self.width / 2, self.height / 2 - north / self.mpp

    def enu(self, col: float, row: float) -> tuple[float, float]:
        return (col - self.width / 2) * self.mpp, (self.height / 2 - row) * self.mpp

    def bounds(self) -> tuple[float, float, float, float]:
        ys, xs = np.where(self.mask > 0)
        if len(xs) == 0:
            raise RuntimeError("coverage overview is empty")
        west, _ = self.enu(xs.min(), ys.max())
        east, _ = self.enu(xs.max(), ys.min())
        _, south = self.enu(xs.min(), ys.max())
        _, north = self.enu(xs.min(), ys.min())
        return west, east, south, north

    def margin(self, east: float, north: float) -> float:
        col, row = self.pixel(east, north)
        if col < 0 or row < 0 or col >= self.width - 1 or row >= self.height - 1:
            return -1e9
        col0 = int(col)
        row0 = int(row)
        fc = col - col0
        fr = row - row0
        d = self.dist
        value = (
            d[row0, col0] * (1 - fc) * (1 - fr)
            + d[row0, col0 + 1] * fc * (1 - fr)
            + d[row0 + 1, col0] * (1 - fc) * fr
            + d[row0 + 1, col0 + 1] * fc * fr
        )
        return float(value)

    def footprint_margin(self, corners: list[tuple[float, float]] | None) -> float:
        if corners is None:
            return -1e9
        p00, p01, p10, p11 = corners
        center = (
            (p00[0] + p01[0] + p10[0] + p11[0]) / 4,
            (p00[1] + p01[1] + p10[1] + p11[1]) / 4,
        )
        points = [
            p00,
            p01,
            p10,
            p11,
            ((p00[0] + p01[0]) / 2, (p00[1] + p01[1]) / 2),
            ((p10[0] + p11[0]) / 2, (p10[1] + p11[1]) / 2),
            ((p00[0] + p10[0]) / 2, (p00[1] + p10[1]) / 2),
            ((p01[0] + p11[0]) / 2, (p01[1] + p11[1]) / 2),
            center,
        ]
        return min(self.margin(*p) for p in points)


def nadir_margin(
    coverage: Coverage,
    east: float,
    north: float,
    altitude: float,
    width: int,
    height: int,
) -> float:
    corners = footprint(east, north, altitude, 0.0, -90.0, width, height)
    return coverage.footprint_margin(corners)


def longest_run(flags: list[bool]) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start: int | None = None
    for index, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def build_route(
    coverage: Coverage,
    altitude: float,
    width: int,
    height: int,
    pass_spacing: float,
    sample: float = ROUTE_SAMPLE_M,
) -> tuple[list[tuple[float, float]], list[float]]:
    """Fit north-south survey passes to the block's nadir-safe footprint area."""
    west, east, south, north = coverage.bounds()
    xs = np.arange(west, east + sample, sample)
    ys = np.arange(south, north + sample, sample)

    def safe(e: float, n: float) -> bool:
        return nadir_margin(coverage, e, n, altitude, width, height) >= NADIR_MARGIN_M

    valid_x = [float(x) for x in xs if any(safe(float(x), float(y)) for y in ys)]
    if not valid_x:
        raise RuntimeError("no nadir-safe camera position found for this block")
    spans: list[list[float]] = [[valid_x[0], valid_x[0]]]
    for x in valid_x[1:]:
        if x - spans[-1][1] <= sample * 1.5:
            spans[-1][1] = x
        else:
            spans.append([x, x])
    lo, hi = max(spans, key=lambda s: s[1] - s[0])

    if hi - lo < pass_spacing * 0.5:
        pass_xs = [(lo + hi) / 2]
    else:
        count = max(2, int((hi - lo) // pass_spacing) + 1)
        pass_xs = [lo + i * (hi - lo) / (count - 1) for i in range(count)]

    corners: list[tuple[float, float]] = []
    kept: list[float] = []
    down = True
    for x in pass_xs:
        flags = [safe(x, float(y)) for y in ys]
        run = longest_run(flags)
        if run is None:
            continue
        y0 = float(ys[run[0]])
        y1 = float(ys[run[1] - 1])
        if y1 - y0 < PHOTO_STEP_M:
            continue
        corners.append((x, y1 if down else y0))
        corners.append((x, y0 if down else y1))
        kept.append(x)
        down = not down
    if not corners:
        raise RuntimeError("coverage mask is too narrow for a survey route")
    return chaikin(corners), kept


def plan(
    block: Block,
    coverage: "Coverage",
    photo_step: float,
    fps: int,
    speed: float,
    width: int = PHOTO_WIDTH,
    height: int = PHOTO_HEIGHT,
    pass_spacing: float = PASS_SPACING_M,
) -> dict:
    polyline, pass_xs = build_route(coverage, ALTITUDE_M, width, height, pass_spacing)
    grid = resample(polyline, photo_step)
    video_samples = resample(polyline, speed / fps)

    nadir_margins = [
        nadir_margin(coverage, east, north, ALTITUDE_M, width, height)
        for east, north in grid
    ]
    min_nadir = min(nadir_margins)
    if min_nadir < NADIR_MARGIN_M:
        raise RuntimeError(
            f"route is too close to the block edge (nadir margin {min_nadir:.1f} m)"
        )

    video_margins = [
        nadir_margin(coverage, east, north, ALTITUDE_M, width, height)
        for east, north in video_samples
    ]
    if min(video_margins) < NADIR_MARGIN_M:
        raise RuntimeError(
            f"video route is too close to the block edge ({min(video_margins):.1f} m)"
        )

    oblique: list[dict] = []
    for east, north in grid:
        for heading in OBLIQUE_HEADINGS:
            for pitch in OBLIQUE_PITCHES:
                corners = footprint(
                    east, north, ALTITUDE_M, heading, pitch, width, height
                )
                if corners is None:
                    continue
                margin = coverage.footprint_margin(corners)
                if margin >= OBLIQUE_MARGIN_M:
                    oblique.append(
                        {
                            "east": east,
                            "north": north,
                            "heading": heading,
                            "pitch": pitch,
                            "margin": margin,
                        }
                    )

    return {
        "block": block.name,
        "altitude_m": ALTITUDE_M,
        "pass_xs_enu": pass_xs,
        "pass_spacing_m": pass_spacing,
        "route_length_m": sum(math.dist(a, b) for a, b in zip(polyline, polyline[1:])),
        "coverage_overview": "coverage/overview_2500.png",
        "coverage_altitude_m": COVERAGE_ALT_M,
        "route_enu": [list(p) for p in polyline],
        "grid": [list(p) for p in grid],
        "nadir_margins_m": nadir_margins,
        "min_nadir_margin_m": min_nadir,
        "video": {
            "fps": fps,
            "speed_mps": speed,
            "frames": len(video_samples),
            "duration_s": len(video_samples) / fps,
            "min_margin_m": min(video_margins),
        },
        "oblique_shots": oblique,
    }


def write_capture_page(block: Block) -> Path:
    template = Path(__file__).resolve().parent / "capture_template.html"
    text = template.read_text(encoding="utf-8").replace("__BLOCK__", block.name)
    target = block.dir / "drone_capture" / "capture.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_text(encoding="utf-8") != text:
        target.write_text(text, encoding="utf-8")
    return target


def open_page(context, url: str):
    page = context.new_page()
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function(
        "window.__ready===true || window.__error", timeout=90000
    )
    if page.evaluate("window.__error || null"):
        raise RuntimeError(page.evaluate("window.__error"))
    return page


def capture_coverage(
    browser,
    block: Block,
    url: str,
    path: Path,
    size: int = COVERAGE_SIZE,
    altitude: float = COVERAGE_ALT_M,
) -> None:
    context = browser.new_context(
        viewport={"width": size, "height": size}, device_scale_factor=1
    )
    try:
        page = open_page(context, url)
        page.evaluate("window.__setSse(8)")
        lat, lon = block.frame.lat, block.frame.lon
        page.evaluate(
            "([lon, lat, h, hd, pd]) => window.__setView(lon, lat, h, hd, pd, 0)",
            [lon, lat, altitude, 0.0, -90.0],
        )
        page.evaluate("window.__nextFrame()")
        page.evaluate("window.__waitTiles(90000)")
        page.evaluate("window.__nextFrame()")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(page.screenshot(type="png"))
    finally:
        context.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", default=DEFAULT_BLOCK)
    parser.add_argument(
        "--mode",
        choices=("coverage", "plan", "photos", "video", "all"),
        default="all",
    )
    parser.add_argument("--tileset", type=Path, default=None)
    parser.add_argument("--coverage", type=Path, default=None)
    parser.add_argument("--url", default=None)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--width", type=int, default=PHOTO_WIDTH)
    parser.add_argument("--height", type=int, default=PHOTO_HEIGHT)
    parser.add_argument("--fps", type=int, default=VIDEO_FPS)
    parser.add_argument("--speed", type=float, default=VIDEO_SPEED_MPS)
    parser.add_argument("--photo-step", type=float, default=PHOTO_STEP_M)
    parser.add_argument("--pass-spacing", type=float, default=PASS_SPACING_M)
    parser.add_argument("--video-sse", type=int, default=8)
    parser.add_argument("--settle", type=float, default=0.35)
    parser.add_argument("--max-photos", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--refresh-coverage", action="store_true")
    args = parser.parse_args()

    block = Block(args.block, args.tileset)
    out = args.out or block.dir / "drone_capture" / "output"
    coverage_path = args.coverage or (
        block.dir / "drone_capture" / "coverage" / "overview_2500.png"
    )
    page_path = write_capture_page(block)

    need_coverage = (
        args.refresh_coverage
        or args.mode == "coverage"
        or not coverage_path.exists()
    )
    needs_browser = need_coverage or args.mode in ("coverage", "photos", "video", "all")

    if not needs_browser:
        coverage = Coverage(coverage_path)
        flight = plan(
            block,
            coverage,
            args.photo_step,
            args.fps,
            args.speed,
            args.width,
            args.height,
            args.pass_spacing,
        )
        write_plan(block, out, flight)
        summarize(flight)
        return 0

    server = ensure_server(args.host, args.port, block.dir)
    try:
        with sync_playwright() as playwright:
            browser, engine = launch_browser(playwright)
            try:
                url = args.url or (
                    f"http://{args.host}:{args.port}/Tile-based%20models/download/"
                    f"{block.name}/drone_capture/capture.html?v={int(time.time())}"
                )
                print(f"renderer: {engine}")
                if need_coverage:
                    started = time.time()
                    capture_coverage(browser, block, url, coverage_path)
                    print(
                        "coverage: %s (%.1f s)"
                        % (coverage_path, time.time() - started)
                    )
                    if args.mode == "coverage":
                        return 0

                coverage = Coverage(coverage_path)
                flight = plan(
                    block,
                    coverage,
                    args.photo_step,
                    args.fps,
                    args.speed,
                    args.width,
                    args.height,
                    args.pass_spacing,
                )
                write_plan(block, out, flight)
                summarize(flight)
                if args.mode == "plan":
                    return 0

                context = browser.new_context(
                    viewport={"width": args.width, "height": args.height},
                    device_scale_factor=1,
                )
                page = open_page(context, url)
                page.evaluate("window.__setSse(4)")
                capture = Capture(page, block, args.width, args.height, args.settle)
                records: list[dict] = []
                photos_dir = out / "photos"
                video_dir = out / "video"
                photos_dir.mkdir(parents=True, exist_ok=True)
                video_dir.mkdir(parents=True, exist_ok=True)
                video_path = video_dir / (
                    f"{block.name}_drone_nadir_{int(ALTITUDE_M)}m.mp4"
                )
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                try:
                    run_photos(args, capture, block, flight, photos_dir, records)
                    if args.mode in ("video", "all"):
                        run_video(
                            args,
                            page,
                            capture,
                            block,
                            flight,
                            video_path,
                            video_dir,
                        )
                    if records:
                        with (out / "shots.csv").open(
                            "w", newline="", encoding="utf-8"
                        ) as handle:
                            writer = csv.DictWriter(
                                handle, fieldnames=list(records[0].keys())
                            )
                            writer.writeheader()
                            writer.writerows(records)
                    if errors:
                        print("page errors:", errors[:5])
                finally:
                    context.close()
            finally:
                browser.close()
    finally:
        if server is not None:
            server.terminate()

    return 0


def run_photos(args, capture, block, flight, photos_dir, records) -> None:
    if args.mode not in ("photos", "all"):
        return
    started = time.time()
    nadir_index = 0
    for east, north in flight["grid"]:
        if args.max_photos and len(records) >= args.max_photos:
            break
        lat, lon = block.frame.to_lla(east, north)
        path = photos_dir / f"nadir_{nadir_index:03d}.jpg"
        capture.photo(path, lat, lon, 0.0, -90.0)
        records.append(
            {
                "file": f"photos/{path.name}",
                "kind": "nadir",
                "lat": lat,
                "lon": lon,
                "altitude_m": ALTITUDE_M,
                "heading_deg": 0.0,
                "pitch_deg": -90.0,
            }
        )
        nadir_index += 1
    for index, shot in enumerate(flight["oblique_shots"]):
        if args.max_photos and len(records) >= args.max_photos:
            break
        lat, lon = block.frame.to_lla(shot["east"], shot["north"])
        path = photos_dir / (
            f"oblique_{index:03d}_h{int(shot['heading']):03d}"
            f"_p{int(shot['pitch']):03d}.jpg"
        )
        capture.photo(path, lat, lon, shot["heading"], shot["pitch"])
        records.append(
            {
                "file": f"photos/{path.name}",
                "kind": "oblique",
                "lat": lat,
                "lon": lon,
                "altitude_m": ALTITUDE_M,
                "heading_deg": shot["heading"],
                "pitch_deg": shot["pitch"],
            }
        )
    print("photos: %d in %.1f s" % (len(records), time.time() - started))


def run_video(args, page, capture, block, flight, video_path, video_dir) -> None:
    page.evaluate(f"window.__setSse({args.video_sse})")
    started = time.time()
    samples = resample(flight["route_enu"], args.speed / args.fps)
    if args.max_frames:
        samples = samples[: args.max_frames]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        raise RuntimeError("could not open video writer")
    try:
        warm = max(1, len(samples) // 40)
        warm_started = time.time()
        for index in range(0, len(samples), warm):
            east, north = samples[index]
            lat, lon = block.frame.to_lla(east, north)
            page.evaluate(
                "([lon, lat, h, hd, pd]) => window.__setView(lon, lat, h, hd, pd, 0)",
                [lon, lat, ALTITUDE_M, 0.0, -90.0],
            )
            page.evaluate("window.__nextFrame()")
            if not page.evaluate("window.__tileset.tilesLoaded"):
                page.evaluate("window.__waitTiles(30000)")
        print("video warm-up %.0f s" % (time.time() - warm_started), flush=True)
        for index, (east, north) in enumerate(samples):
            lat, lon = block.frame.to_lla(east, north)
            capture.view(lat, lon, 0.0, -90.0)
            writer.write(capture.frame())
            if index and index % 30 == 0:
                elapsed = time.time() - started
                rate = index / max(elapsed, 1e-6)
                remaining = (len(samples) - index) / max(rate, 1e-6)
                print(
                    "video %d/%d  %.1f fps  eta %.0f s"
                    % (index, len(samples), rate, remaining),
                    flush=True,
                )
    finally:
        writer.release()
    print(
        "video: %s (%.1f MB, %.1f s)"
        % (video_path, video_path.stat().st_size / 1e6, time.time() - started)
    )


def write_plan(block: Block, out: Path, flight: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plan_out = json.loads(json.dumps(flight))
    plan_out["route_lla"] = [
        {"lon": block.frame.to_lla(e, n)[1], "lat": block.frame.to_lla(e, n)[0]}
        for e, n in flight["route_enu"]
    ]
    plan_out.pop("route_enu")
    (out / "flight_plan.json").write_text(
        json.dumps(plan_out, indent=2), encoding="utf-8"
    )


def summarize(flight: dict) -> None:
    print(
        "route %.0f m | passes %d | grid %d | nadir margin %.1f m | "
        "oblique %d | video %d frames %.0f s"
        % (
            flight["route_length_m"],
            len(flight["pass_xs_enu"]),
            len(flight["grid"]),
            flight["min_nadir_margin_m"],
            len(flight["oblique_shots"]),
            flight["video"]["frames"],
            flight["video"]["duration_s"],
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
