"""Add camera-aligned depth to the four drive-view videos of a tile.

By default depth is ray cast from the dense Individualised mesh that backs the
tile's labelled point cloud.  ``--source pointcloud`` instead projects the
labelled points with a CPU z-buffer.  Sparse gaps are inpainted and large
below-horizon gaps use a locally fitted road plane.  The camera timeline and
intrinsics are read back from ``metadata/capture_report.json``, so the depth
maps stay registered to ``original/*.mp4``.

Example:
    python render_depth.py --tile 11-NW-19B
    python render_depth.py --tile 11-SW-8D --views front,left
    python render_depth.py --tile 11-NW-19B --max-frames 120 --no-png
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from tile import load_tile  # noqa: E402

try:
    import open3d as o3d
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Open3D is required for depth rendering: pip install open3d") from exc


DEFAULT_FOV_DEG = 60.0
DEFAULT_MAX_POINTS = 1_900_000
OPEN3D_POINT_LIMIT = 2_000_000
DEFAULT_ENCODE_MIN = 0.0
DEFAULT_ENCODE_MAX = 300.0

_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


@dataclass
class View:
    file: str
    key: str
    yaw_offset: float
    pitch: float
    frames: int
    fps: float
    width: int
    height: int


@dataclass
class Pose:
    eye: np.ndarray
    fwd: np.ndarray
    right: np.ndarray
    up: np.ndarray
    heading: float
    route_index: int
    east: float
    north: float
    z: float


def read_ply_xyz(path: Path, with_labels: bool = False):
    """Read x/y/z (and optionally semantic_id/source) from a binary PLY."""
    with open(path, "rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        fmt = None
        count = 0
        fields: list[tuple[str, str]] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"truncated PLY header: {path}")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == b"format":
                fmt = parts[1].decode("ascii")
            elif parts[0] == b"element" and parts[1] == b"vertex":
                count = int(parts[2])
            elif parts[0] == b"property":
                if len(parts) >= 3 and parts[1] != b"list":
                    fields.append((
                        parts[2].decode("ascii"),
                        _PLY_TYPES[parts[1].decode("ascii")],
                    ))
            elif parts[0] == b"end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"only binary_little_endian PLY is supported: {path}")
        if not {"x", "y", "z"}.issubset({name for name, _ in fields}):
            raise ValueError(f"missing x/y/z properties in {path}")
        dtype = np.dtype(fields)
        data = np.fromfile(handle, dtype=dtype, count=count)
        if len(data) != count:
            raise ValueError(f"expected {count} points, got {len(data)}: {path}")
        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
        if not with_labels:
            return xyz
        names = {name for name, _ in fields}
        semantic = data["semantic_id"] if "semantic_id" in names else np.zeros(count, np.uint8)
        source = data["source"] if "source" in names else np.zeros(count, np.uint8)
        if {"nx", "ny", "nz"}.issubset(names):
            normal = np.column_stack([data["nx"], data["ny"], data["nz"]]).astype(np.float32)
        else:
            normal = None
        return xyz, semantic, source, normal


def load_views(tile) -> tuple[list[View], dict]:
    report_path = tile.out_dir / "metadata" / "capture_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"missing {report_path}; run capture_views.py --tile {tile.name} first"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    views = []
    for item in report.get("originals", []):
        file_name = str(Path(item["file"]))
        views.append(
            View(
                file=file_name,
                key=str(item.get("view") or Path(file_name).stem.split("_", 1)[-1]),
                yaw_offset=float(item["yaw_offset_deg"]),
                pitch=float(item["pitch_deg"]),
                frames=int(item["frames"]),
                fps=float(item.get("fps", report.get("fps", 60))),
                width=int(item.get("width", 1920)),
                height=int(item.get("height", 1080)),
            )
        )
    if not views:
        raise RuntimeError(f"no videos listed in {report_path}")
    return views, report


def route_step(points: list[dict]) -> float:
    s = np.array([float(p["s"]) for p in points], dtype=np.float64)
    if len(s) < 2:
        return 0.5
    step = float(np.median(np.diff(s)))
    return step if step > 0 else 0.5


def route_index_for_frame(frame: int, frames: int, start_s: float, end_s: float,
                          route_start: float, step: float, count: int) -> int:
    if frames <= 1:
        s = start_s
    else:
        s = start_s + (end_s - start_s) * frame / (frames - 1)
    return int(max(0, min(count - 1, round((s - route_start) / step))))


def pose_for_index(index: int, points: list[dict], yaw_offset: float, pitch: float,
                   origin: np.ndarray, right_offset: float, eye_height: float,
                   z_offset: float) -> Pose:
    point = points[index]
    route_heading = math.radians(float(point["heading"]))
    east = float(point["east"]) + math.cos(route_heading) * right_offset
    north = float(point["north"]) - math.sin(route_heading) * right_offset
    z = float(point["z_hkpd"]) + z_offset + eye_height
    eye = np.array([east, north, z], dtype=np.float64) - origin

    heading = float(point["heading"]) + yaw_offset
    hd = math.radians(heading)
    pd = math.radians(pitch)
    fwd = np.array([math.sin(hd) * math.cos(pd), math.cos(hd) * math.cos(pd), math.sin(pd)])
    right = np.array([math.cos(hd), -math.sin(hd), 0.0])
    up = np.cross(right, fwd)
    return Pose(eye, fwd, right, up, heading, index, east, north, z)


def select_points(xyz: np.ndarray, route_xy: np.ndarray, near_radius: float,
                  corridor_radius: float, max_points: int, seed: int) -> np.ndarray:
    dist, _ = cKDTree(route_xy).query(xyz[:, :2], workers=-1)
    rng = np.random.default_rng(seed)
    near = np.where(dist < near_radius)[0]
    if len(near) >= max_points:
        return near[rng.choice(len(near), size=max_points, replace=False)]
    rest = np.where((dist >= near_radius) & (dist < corridor_radius))[0]
    need = max_points - len(near)
    if need > 0 and len(rest):
        picked = rest[rng.choice(len(rest), size=min(need, len(rest)), replace=False)]
        near = np.concatenate([near, picked])
    return np.sort(near)


def precompute_ground_planes(points: list[dict], z_offset: float, radius: float) -> list[tuple[float, float, float]]:
    east = np.array([float(p["east"]) for p in points], dtype=np.float64)
    north = np.array([float(p["north"]) for p in points], dtype=np.float64)
    z = np.array([float(p["z_hkpd"]) + z_offset for p in points], dtype=np.float64)

    def fit(selection: np.ndarray):
        a = np.column_stack([east[selection], north[selection], np.ones(int(selection.sum()))])
        coef, *_ = np.linalg.lstsq(a, z[selection], rcond=None)
        return float(coef[0]), float(coef[1]), float(coef[2])

    global_fit = fit(np.ones(len(points), dtype=bool))
    planes = []
    for i in range(len(points)):
        d = np.hypot(east - east[i], north - north[i])
        selection = d < radius
        planes.append(fit(selection) if int(selection.sum()) >= 10 else global_fit)
    return planes


def _labels_root(tile) -> Path:
    return HERE.parent.parent / "Individualised models" / "download" / f"{tile.name}_GLTF"


def build_individualised_mesh(tile, cache_path: Path, rebuild: bool = False):
    """Merge the tile's Individualised glTF meshes into one Open3D mesh."""
    labels_root = _labels_root(tile)
    if cache_path.exists() and not rebuild:
        mesh = o3d.io.read_triangle_mesh(str(cache_path))
        if len(mesh.triangles):
            return mesh
    if not labels_root.is_dir():
        return None

    from labelled_pointcloud.gltf_io import load_gltf
    from labelled_pointcloud.sources import _individualised_to_world, _iter_gltf_triangles

    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    vertex_offset = 0
    total_faces = 0
    started = time.time()
    for folder in sorted(labels_root.iterdir()):
        if not folder.is_dir():
            continue
        for obj in sorted(folder.iterdir()):
            gltf_path = obj / f"{obj.name}.gltf"
            if not gltf_path.exists():
                continue
            try:
                doc = load_gltf(str(gltf_path))
                for pos_w, _normals, indices in _iter_gltf_triangles(doc):
                    pos = _individualised_to_world(pos_w, 0.0).astype(np.float32)
                    tri = indices.reshape(-1, 3).astype(np.int64) if indices is not None else (
                        np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
                    )
                    if len(tri) == 0:
                        continue
                    vertices.append(pos)
                    faces.append(tri + vertex_offset)
                    vertex_offset += len(pos)
                    total_faces += len(tri)
            except Exception as exc:  # noqa: BLE001
                print(f"warning: failed mesh {gltf_path}: {exc}", flush=True)
    if not vertices:
        return None
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.concatenate(vertices, axis=0))
    mesh.triangles = o3d.utility.Vector3iVector(np.concatenate(faces, axis=0).astype(np.int32))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    if len(mesh.vertices) > 1_950_000:
        target = 1_800_000
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target)
    mesh.compute_vertex_normals()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(cache_path), mesh)
    print(
        f"built tile mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} triangles, "
        f"{time.time() - started:.0f} s",
        flush=True,
    )
    return mesh


def project_pointcloud_depth(points: np.ndarray, pose: Pose, width: int, height: int,
                             focal: float, near: float, far: float) -> np.ndarray:
    fwd = pose.fwd.astype(np.float32)
    right = pose.right.astype(np.float32)
    up = pose.up.astype(np.float32)
    rel = points - pose.eye.astype(np.float32)
    z = rel @ fwd
    keep = (z > near) & (z < far)
    if not keep.any():
        return np.full((height, width), np.inf, dtype=np.float32)
    rel = rel[keep]
    z = z[keep]
    x = rel @ right
    y = rel @ up
    u = np.rint(focal * x / z + width / 2.0).astype(np.int32)
    v = np.rint(-focal * y / z + height / 2.0).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not inside.any():
        return np.full((height, width), np.inf, dtype=np.float32)
    flat = v[inside].astype(np.int64) * width + u[inside]
    depth = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(depth, flat, z[inside])
    return depth.reshape(height, width)


def cast_mesh_depth(scene, pose: Pose, width: int, height: int, focal: float,
                    near: float, far: float) -> np.ndarray:
    u = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0) / focal
    v = (np.arange(height, dtype=np.float32) + 0.5 - height / 2.0) / focal
    dx = pose.fwd[0] + pose.right[0] * u[None, :] - pose.up[0] * v[:, None]
    dy = pose.fwd[1] + pose.right[1] * u[None, :] - pose.up[1] * v[:, None]
    dz = pose.fwd[2] + pose.right[2] * u[None, :] - pose.up[2] * v[:, None]
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= norm
    dy /= norm
    dz /= norm
    rays = np.stack([
        np.full((height, width), pose.eye[0], np.float32),
        np.full((height, width), pose.eye[1], np.float32),
        np.full((height, width), pose.eye[2], np.float32),
        dx, dy, dz,
    ], axis=-1).reshape(-1, 6).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = result["t_hit"].numpy().reshape(height, width)
    depth = t_hit * (dx * pose.fwd[0] + dy * pose.fwd[1] + dz * pose.fwd[2])
    valid = np.isfinite(depth) & (depth > near) & (depth < far) & (t_hit > 0)
    return np.where(valid, depth.astype(np.float32), np.inf)


def ground_depth(pose: Pose, plane: tuple[float, float, float], origin: np.ndarray,
                 width: int, height: int, focal: float, near: float, far: float) -> np.ndarray:
    a, b, c = plane
    u = (np.arange(width, dtype=np.float64) + 0.5 - width / 2.0) / focal
    v = (np.arange(height, dtype=np.float64) + 0.5 - height / 2.0) / focal
    dx = pose.fwd[0] + pose.right[0] * u[None, :] - pose.up[0] * v[:, None]
    dy = pose.fwd[1] + pose.right[1] * u[None, :] - pose.up[1] * v[:, None]
    dz = pose.fwd[2] + pose.right[2] * u[None, :] - pose.up[2] * v[:, None]
    length = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= length
    dy /= length
    dz /= length
    denom = dz - a * dx - b * dy
    plane_z = a * (pose.eye[0] + origin[0]) + b * (pose.eye[1] + origin[1]) + c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z - pose.eye[2]) / denom
        depth = t * (dx * pose.fwd[0] + dy * pose.fwd[1] + dz * pose.fwd[2])
    valid = np.isfinite(depth) & (t > near) & (t < far) & (depth > near) & (dz < -0.005)
    return np.where(valid, depth.astype(np.float32), np.inf)


def sky_mask(rgb: np.ndarray, threshold: int) -> np.ndarray:
    black = (rgb.max(axis=2) <= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(black, connectivity=8)
    sky = np.zeros(black.shape, dtype=bool)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_TOP] == 0:
            sky |= labels == label
    if sky.any():
        sky = cv2.dilate(sky.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return sky


def fill_depth(depth: np.ndarray, valid: np.ndarray, sky: np.ndarray,
               ground: np.ndarray, fill_radius: float, smooth: int,
               far: float, mode: str = "inpaint", inpaint_radius: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    invalid = ~valid
    sky = sky & invalid
    holes = invalid & ~sky
    if mode == "nearest":
        distance, indices = distance_transform_edt(invalid, return_indices=True)
        nearest = depth[indices[0], indices[1]]
        filled = np.where(valid, depth, np.nan).astype(np.float32)
        fill = holes & (distance <= fill_radius) & np.isfinite(nearest)
        filled[fill] = nearest[fill]
        ground_fill = holes & np.isfinite(ground)
        filled[ground_fill] = ground[ground_fill]
    else:
        base = np.where(valid, depth, 0.0).astype(np.float32)
        inpainted = cv2.inpaint(base, holes.astype(np.uint8), inpaint_radius, cv2.INPAINT_TELEA)
        filled = np.where(valid, depth, inpainted).astype(np.float32)
        distance = distance_transform_edt(invalid)
        ground_fill = holes & np.isfinite(ground)
        filled[ground_fill] = ground[ground_fill]
        filled[sky] = np.nan

    if smooth > 1:
        work = np.where(np.isfinite(filled), filled, far).astype(np.float32)
        work = median_filter(work, size=smooth)
        filled = np.where(sky, np.nan, work).astype(np.float32)
    return filled, ground_fill


def colorize(depth: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    valid = np.isfinite(depth)
    values = np.where(valid, depth, vmin)
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    image = cv2.applyColorMap(
        np.rint((1.0 - t) * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    image[~valid] = (0, 0, 0)
    return image


def encode_depth(depth: np.ndarray, dmin: float, dmax: float) -> np.ndarray:
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    valid = np.isfinite(depth) & (depth > dmin) & (depth < 1e6)
    if not valid.any():
        return encoded
    scale = (dmax - dmin) / 65534.0
    codes = np.rint((depth[valid] - dmin) / scale).astype(np.int32) + 1
    encoded[valid] = np.clip(codes, 1, 65535).astype(np.uint16)
    return encoded


def decode_depth(code: np.ndarray, dmin: float, dmax: float) -> tuple[np.ndarray, np.ndarray]:
    scale = (dmax - dmin) / 65534.0
    valid = code > 0
    depth = np.full(code.shape, np.nan, dtype=np.float32)
    depth[valid] = dmin + (code[valid].astype(np.float32) - 1.0) * scale
    return depth, valid


def video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {path}")
    return writer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="11-NW-19B")
    parser.add_argument("--source", choices=("auto", "mesh", "pointcloud"), default="auto",
                        help="dense Individualised mesh (default), labelled point cloud, or auto")
    parser.add_argument("--mesh-cache", default="", help="merged mesh cache path")
    parser.add_argument("--rebuild-mesh", action="store_true")
    parser.add_argument("--views", default="", help="comma-separated view keys, e.g. front,left")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--render-width", type=int, default=0,
                        help="internal depth width; default half the video width")
    parser.add_argument("--render-height", type=int, default=0,
                        help="internal depth height; default half the video height")
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    parser.add_argument("--near-radius", type=float, default=120.0)
    parser.add_argument("--corridor-radius", type=float, default=350.0)
    parser.add_argument("--fill-mode", choices=("inpaint", "nearest"), default="inpaint")
    parser.add_argument("--mesh-fill", dest="mesh_fill", action="store_true", default=True,
                        help="apply hole inpainting/road-plane fill to a dense mesh render (default)")
    parser.add_argument("--no-mesh-fill", dest="mesh_fill", action="store_false",
                        help="keep mesh depth holes unfilled")
    parser.add_argument("--fill-radius", type=float, default=15.0,
                        help="inpaint mode: holes farther than this from depth use the road plane")
    parser.add_argument("--inpaint-radius", type=float, default=5.0)
    parser.add_argument("--ground-tolerance", type=float, default=0.75,
                        help="snap point depths within this distance of the road plane to the plane")
    parser.add_argument("--ground-clearance", type=float, default=2.0,
                        help="drop horizontal ground points below this height before rendering; 0 disables")
    parser.add_argument("--smooth", type=int, default=7, help="median filter size after filling; 0 disables")
    parser.add_argument("--sky-threshold", type=int, default=8)
    parser.add_argument("--near", type=float, default=0.3)
    parser.add_argument("--far", type=float, default=400.0)
    parser.add_argument("--fov-deg", type=float, default=DEFAULT_FOV_DEG)
    parser.add_argument("--vis-min", type=float, default=0.5)
    parser.add_argument("--vis-max", type=float, default=200.0)
    parser.add_argument("--encode-min", type=float, default=DEFAULT_ENCODE_MIN)
    parser.add_argument("--encode-max", type=float, default=DEFAULT_ENCODE_MAX)
    parser.add_argument("--z-offset", default="auto",
                        help="'auto' reads vertical_offset_m from capture_report.json; otherwise metres")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--depth-video-scale", choices=("video", "native"), default="video",
                        help="write the depth-only video at video resolution or at render resolution")
    parser.add_argument("--no-video", action="store_true", help="skip depth/rgbd/overlay video writers")
    parser.add_argument("--png-scale", choices=("native", "video"), default="native",
                        help="write 16-bit depth PNG at the render resolution or at video resolution")
    parser.add_argument("--no-rgbd", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args(argv)

    tile = load_tile(args.tile)
    views, report = load_views(tile)
    requested = {v.strip() for v in args.views.split(",") if v.strip()}
    if requested:
        views = [view for view in views if view.key in requested]
        if not views:
            raise RuntimeError(f"no matching views; available: front, rear, left, right")
    max_points = min(args.max_points, OPEN3D_POINT_LIMIT)
    if max_points < args.max_points:
        print(f"max points capped at {OPEN3D_POINT_LIMIT:,} by the point projection budget", flush=True)

    if args.z_offset == "auto":
        z_offset = float(report.get("vertical_offset_m", 0.0))
        if "vertical_offset_m" not in report:
            print("vertical_offset_m not stored in capture_report.json; assuming 0 m", flush=True)
    else:
        z_offset = float(args.z_offset)

    route_path = tile.data_dir / "drive_route.json"
    if not route_path.exists():
        raise FileNotFoundError(f"missing route: {route_path}; run build_route.py")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    points = route["points"]
    route_start = float(points[0]["s"])
    step = route_step(points)
    start_s = float(report["drive_start_s"])
    end_s = float(report["drive_end_s"])
    if start_s < route_start:
        start_s += route_start
        end_s += route_start
        print(
            f"capture report stores route-relative s; shifted start/end by {route_start:g} m",
            flush=True,
        )
    origin = np.array(
        [float(np.median([p["east"] for p in points])),
         float(np.median([p["north"] for p in points])),
         0.0]
    )

    camera = report.get("camera", {})
    right_offset = float(camera.get("right_offset_m", 0.35))
    eye_height = float(camera.get("eye_height_m", 1.50))

    print(f"tile {tile.name}: {len(points)} route points, {len(views)} view(s)", flush=True)
    print(f"z offset: {z_offset:+.3f} m", flush=True)

    depth_dir = tile.out_dir / "depth"
    frames_dir = depth_dir / "frames"
    depth_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_png:
        frames_dir.mkdir(parents=True, exist_ok=True)

    planes = precompute_ground_planes(points, z_offset, radius=220.0)
    use_mesh = args.source in {"auto", "mesh"}
    mesh = None
    if use_mesh:
        mesh_cache = Path(args.mesh_cache) if args.mesh_cache else depth_dir / "tile_mesh.ply"
        mesh = build_individualised_mesh(tile, mesh_cache, rebuild=args.rebuild_mesh)
        if mesh is None and args.source == "mesh":
            raise FileNotFoundError(f"no Individualised mesh for tile {tile.name}")
        if mesh is None:
            print("Individualised mesh unavailable; falling back to the labelled point cloud", flush=True)
            use_mesh = False
    scene = None
    if use_mesh:
        mesh.translate((-origin[0], -origin[1], z_offset))
        geometry_source = "individualised_mesh"
        xyz = None
        points_total = 0
        selected = np.empty(0, dtype=np.int64)
        tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tensor_mesh)
        print(
            f"geometry: Individualised mesh ({len(mesh.vertices):,} vertices, "
            f"{len(mesh.triangles):,} triangles, CPU ray casting)",
            flush=True,
        )
    else:
        print(f"point cloud: {tile.cloud}", flush=True)
        xyz, semantic, source, normal = read_ply_xyz(tile.cloud, with_labels=True)
        points_total = len(xyz)
        route_xy_orig = np.array([[float(p["east"]), float(p["north"])] for p in points])
        dist_to_route, nearest_route = cKDTree(route_xy_orig).query(xyz[:, :2], workers=-1)
        keep = dist_to_route < args.corridor_radius
        remove = keep & ((semantic == 3) | (source == 3))
        if remove.any():
            removed = int(remove.sum())
            xyz = xyz[~remove]
            semantic = semantic[~remove]
            source = source[~remove]
            normal = normal[~remove] if normal is not None else None
            dist_to_route = dist_to_route[~remove]
            nearest_route = nearest_route[~remove]
            print(f"dropped {removed:,} terrain/road points", flush=True)
        if args.ground_clearance > 0 and len(xyz):
            plane_coef = np.array(planes, dtype=np.float64)[nearest_route]
            plane_z = (
                plane_coef[:, 0] * xyz[:, 0]
                + plane_coef[:, 1] * xyz[:, 1]
                + plane_coef[:, 2]
            )
            horizontal = np.abs(normal[:, 2]) > 0.45 if normal is not None else np.ones(len(xyz), bool)
            ground_like = (
                (dist_to_route < args.corridor_radius)
                & (np.abs(xyz[:, 2] + z_offset - plane_z) < args.ground_clearance)
                & (horizontal | (semantic != 0))
            )
            removed = int(ground_like.sum())
            if removed:
                xyz = xyz[~ground_like]
                print(f"dropped {removed:,} low horizontal/ground points", flush=True)

        xyz[:, 2] += z_offset
        xyz -= origin
        route_xy = np.array([[float(p["east"]) - origin[0], float(p["north"]) - origin[1]] for p in points])
        selected = select_points(
            xyz, route_xy, args.near_radius, args.corridor_radius, max_points, args.seed
        )
        if len(selected) == 0:
            raise RuntimeError("no point cloud points near the route; check the tile route and cloud")
        print(f"selected {len(selected):,} of {len(xyz):,} points", flush=True)
        cloud_points = xyz[selected].astype(np.float32)
        geometry_source = "pointcloud"

    first = views[0]
    render_w = args.render_width or max(1, first.width // 2)
    render_h = args.render_height or max(1, first.height // 2)
    out_w, out_h = first.width, first.height
    depth_video_w = render_w if args.depth_video_scale == "native" else out_w
    depth_video_h = render_h if args.depth_video_scale == "native" else out_h
    focal = 0.5 * render_w / math.tan(math.radians(args.fov_deg) / 2.0)

    pose_rows = []
    summary = {}
    previews: dict[str, np.ndarray] = {}
    apex = route.get("apex", {})
    apex_s = apex.get("s")
    if apex_s is None and "east" in apex and "north" in apex:
        d2 = [
            (float(p["east"]) - float(apex["east"])) ** 2
            + (float(p["north"]) - float(apex["north"])) ** 2
            for p in points
        ]
        apex_s = float(points[int(np.argmin(d2))]["s"])
    if apex_s is None:
        apex_s = start_s
    elif float(apex_s) < route_start:
        apex_s = float(apex_s) + route_start
    apex_s = float(apex_s)
    span = end_s - start_s
    started_all = time.time()

    raw_root = depth_dir / ".raw_depth"

    for view in views:
        video_path = tile.out_dir / view.file
        if not video_path.exists():
            raise FileNotFoundError(f"missing video: {video_path}")
        total = view.frames
        if args.max_frames:
            total = min(total, args.max_frames)
        apex_frame = int(round((apex_s - start_s) / span * (view.frames - 1))) if span > 0 else 0
        apex_frame = max(0, min(total - 1, apex_frame))

        raw_dir = raw_root / view.key
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{view.key}] pass 1/2: render {total} depth frames at {view.fps:g} fps", flush=True)
        started = time.time()
        stats_coverage = 0.0
        try:
            for frame in range(total):
                index = route_index_for_frame(
                    frame, view.frames, start_s, end_s, route_start, step, len(points)
                )
                pose = pose_for_index(
                    index, points, view.yaw_offset, view.pitch, origin,
                    right_offset, eye_height, z_offset,
                )
                if use_mesh:
                    raw = cast_mesh_depth(
                        scene, pose, render_w, render_h, focal, args.near, args.far
                    )
                else:
                    raw = project_pointcloud_depth(
                        cloud_points, pose, render_w, render_h, focal, args.near, args.far
                    )
                valid = np.isfinite(raw) & (raw > args.near) & (raw < args.far)
                stats_coverage += float(valid.mean())
                cv2.imwrite(
                    str(raw_dir / f"{frame:06d}.png"),
                    encode_depth(raw, args.encode_min, args.encode_max),
                )
                pose_rows.append([
                    view.key, frame, index,
                    f"{pose.east:.4f}", f"{pose.north:.4f}", f"{pose.z:.4f}",
                    f"{pose.fwd[0]:.6f}", f"{pose.fwd[1]:.6f}", f"{pose.fwd[2]:.6f}",
                    f"{pose.right[0]:.6f}", f"{pose.right[1]:.6f}", f"{pose.right[2]:.6f}",
                    f"{pose.up[0]:.6f}", f"{pose.up[1]:.6f}", f"{pose.up[2]:.6f}",
                    f"{pose.heading:.4f}", f"{view.pitch:.4f}",
                ])
                if frame == 0 or (frame + 1) % 200 == 0 or frame + 1 == total:
                    elapsed = time.time() - started
                    rate = (frame + 1) / max(elapsed, 1e-6)
                    eta = (total - frame - 1) / max(rate, 1e-6)
                    print(
                        f"  render {frame + 1}/{total}  {rate:.1f} fps  eta {eta:.0f} s  "
                        f"depth {valid.mean() * 100:.0f}%",
                        flush=True,
                    )
        finally:
            pass

        if args.no_video and args.no_png:
            shutil.rmtree(raw_dir, ignore_errors=True)
            summary[view.key] = {
                "frames": total,
                "fps": view.fps,
                "mean_depth_coverage": stats_coverage / max(total, 1),
                "outputs": {},
            }
            print(f"[{view.key}] render-only done in {time.time() - started:.1f} s", flush=True)
            continue

        print(f"\n[{view.key}] pass 2/2: fill and write outputs", flush=True)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"could not open video: {video_path}")
        depth_writer = None if args.no_video else video_writer(
            depth_dir / f"{view.key}_depth.mp4", view.fps, depth_video_w, depth_video_h
        )
        rgbd_writer = None
        overlay_writer = None
        if not args.no_video and not args.no_rgbd:
            rgbd_writer = video_writer(depth_dir / f"{view.key}_rgbd.mp4", view.fps, out_w, out_h // 2)
        if not args.no_video and not args.no_overlay:
            overlay_writer = video_writer(depth_dir / f"{view.key}_overlay.mp4", view.fps, out_w, out_h)

        stats_depth = 0.0
        stats_ground = 0.0
        ok_frames = 0
        started_process = time.time()
        try:
            for frame in range(total):
                ok, rgb = capture.read()
                if not ok or rgb is None:
                    raise RuntimeError(f"failed to decode {video_path} frame {frame}")
                if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
                    rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
                small_rgb = cv2.resize(rgb, (render_w, render_h), interpolation=cv2.INTER_AREA)

                index = route_index_for_frame(
                    frame, view.frames, start_s, end_s, route_start, step, len(points)
                )
                pose = pose_for_index(
                    index, points, view.yaw_offset, view.pitch, origin,
                    right_offset, eye_height, z_offset,
                )
                code = cv2.imread(str(raw_dir / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
                if code is None:
                    raise RuntimeError(f"missing raw depth frame {frame}")
                depth, valid = decode_depth(code, args.encode_min, args.encode_max)
                sky = sky_mask(small_rgb, args.sky_threshold)
                if use_mesh and not args.mesh_fill:
                    sky = sky & ~valid
                    filled = np.where(sky, np.nan, depth).astype(np.float32)
                    rows = np.arange(render_h, dtype=np.int64)[:, None]
                    last = np.where(np.isfinite(filled), rows, -1)
                    last = np.maximum.accumulate(last, axis=0)
                    cols = np.arange(render_w, dtype=np.int64)[None, :]
                    source = filled[np.clip(last, 0, render_h - 1), cols]
                    fill_mask = ~np.isfinite(filled) & (last >= 0)
                    filled[fill_mask] = source[fill_mask]
                    ground_fill = np.zeros_like(valid)
                else:
                    ground = ground_depth(
                        pose, planes[index], origin, render_w, render_h, focal, args.near, args.far
                    )
                    with np.errstate(invalid="ignore"):
                        ground_match = valid & np.isfinite(ground) & (
                            np.abs(depth - ground) <= args.ground_tolerance
                        )
                    depth = np.where(ground_match, ground, depth).astype(np.float32)
                    filled, ground_fill = fill_depth(
                        depth, valid, sky, ground, args.fill_radius, args.smooth, args.far,
                        mode=args.fill_mode, inpaint_radius=args.inpaint_radius,
                    )
                good = np.isfinite(filled)
                if good.any():
                    stats_depth += float(np.mean(filled[good]))
                stats_ground += float(ground_fill.mean())

                color_small = colorize(filled, args.vis_min, args.vis_max)
                color_full = cv2.resize(color_small, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                if depth_writer is not None:
                    depth_frame = color_small if args.depth_video_scale == "native" else color_full
                    if depth_frame.shape[1] != depth_video_w or depth_frame.shape[0] != depth_video_h:
                        depth_frame = cv2.resize(
                            depth_frame, (depth_video_w, depth_video_h), interpolation=cv2.INTER_NEAREST
                        )
                    depth_writer.write(depth_frame)

                rgbd_frame = None
                if rgbd_writer is not None:
                    half_w, half_h = out_w // 2, out_h // 2
                    rgb_half = cv2.resize(rgb, (half_w, half_h), interpolation=cv2.INTER_AREA)
                    depth_half = cv2.resize(color_full, (half_w, half_h), interpolation=cv2.INTER_AREA)
                    rgbd_frame = np.hstack([rgb_half, depth_half])
                    rgbd_writer.write(rgbd_frame)
                overlay_frame = None
                if overlay_writer is not None:
                    overlay_frame = cv2.addWeighted(rgb, 0.55, color_full, 0.45, 0.0)
                    overlay_writer.write(overlay_frame)

                if frame == apex_frame:
                    previews[view.key] = color_full.copy()
                    cv2.imwrite(str(depth_dir / f"preview_{view.key}.jpg"), color_full)
                    if overlay_frame is not None:
                        cv2.imwrite(str(depth_dir / f"preview_{view.key}_overlay.jpg"), overlay_frame)
                    if rgbd_frame is not None:
                        cv2.imwrite(str(depth_dir / f"preview_{view.key}_rgbd.jpg"), rgbd_frame)

                if not args.no_png:
                    depth_png = filled
                    if args.png_scale == "video":
                        depth_png = cv2.resize(filled, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                    out_dir = frames_dir / view.key
                    out_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_dir / f"{frame:06d}.png"),
                                encode_depth(depth_png, args.encode_min, args.encode_max))
                ok_frames += 1

                if frame == 0 or (frame + 1) % 200 == 0 or frame + 1 == total:
                    elapsed = time.time() - started_process
                    rate = (frame + 1) / max(elapsed, 1e-6)
                    eta = (total - frame - 1) / max(rate, 1e-6)
                    print(
                        f"  write {frame + 1}/{total}  {rate:.1f} fps  eta {eta:.0f} s  "
                        f"filled {good.mean() * 100:.0f}%",
                        flush=True,
                    )
        finally:
            capture.release()
            if depth_writer is not None:
                depth_writer.release()
            if rgbd_writer is not None:
                rgbd_writer.release()
            if overlay_writer is not None:
                overlay_writer.release()
            shutil.rmtree(raw_dir, ignore_errors=True)

        if ok_frames:
            summary[view.key] = {
                "frames": ok_frames,
                "fps": view.fps,
                "source_video": str(video_path.relative_to(tile.out_dir)),
                "mean_depth_coverage": stats_coverage / max(total, 1),
                "mean_depth_m": stats_depth / ok_frames,
                "mean_ground_fill_fraction": stats_ground / ok_frames,
                "outputs": {
                    "depth": None if args.no_video else f"depth/{view.key}_depth.mp4",
                    "rgbd": None if args.no_video or args.no_rgbd else f"depth/{view.key}_rgbd.mp4",
                    "overlay": None if args.no_video or args.no_overlay else f"depth/{view.key}_overlay.mp4",
                    "frames_png": None if args.no_png else f"depth/frames/{view.key}/",
                },
            }
        print(f"[{view.key}] done in {time.time() - started:.1f} s", flush=True)

    if previews:
        tiles = []
        for key in sorted(previews):
            tile_img = cv2.resize(previews[key], (out_w // 2, out_h // 2), interpolation=cv2.INTER_AREA)
            cv2.putText(tile_img, key, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile_img)
        sheet = (
            np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
            if len(tiles) >= 4 else np.hstack(tiles)
        )
        cv2.imwrite(str(depth_dir / "contact_sheet.jpg"), sheet)

    if pose_rows:
        poses_path = depth_dir / "camera_poses.csv"
        with open(poses_path, "w", encoding="utf-8", newline="") as handle:
            handle.write(
                "view,frame,route_index,east,north,z,fwd_e,fwd_n,fwd_u,"
                "right_e,right_n,right_u,up_e,up_n,up_u,heading_deg,pitch_deg\n"
            )
            for row in pose_rows:
                handle.write(",".join(str(value) for value in row) + "\n")

    meta = {
        "tile": tile.name,
        "source": geometry_source,
        "geometry": {
            "mesh": geometry_source == "individualised_mesh",
            "mesh_vertices": int(len(mesh.vertices)) if use_mesh else 0,
            "mesh_triangles": int(len(mesh.triangles)) if use_mesh else 0,
            "mesh_cache": str(mesh_cache) if use_mesh else None,
            "point_cloud": None if use_mesh else str(tile.cloud),
            "points_available": int(points_total),
            "points_after_ground_filter": int(len(xyz)) if xyz is not None else 0,
            "points_used": int(len(selected)),
        },
        "z_offset_m": z_offset,
        "depth_definition": "camera-space z depth (metres along the forward axis)",
        "camera": {
            "fov_deg": args.fov_deg,
            "fov_axis": "horizontal",
            "near_m": args.near,
            "far_m": args.far,
            "right_offset_m": right_offset,
            "eye_height_m": eye_height,
        },
        "render_resolution": [render_w, render_h],
        "video_resolution": [out_w, out_h],
        "depth_video_resolution": [depth_video_w, depth_video_h],
        "settings": {
            "near_radius_m": args.near_radius,
            "corridor_radius_m": args.corridor_radius,
            "fill_radius_px": args.fill_radius,
            "smooth": args.smooth,
            "sky_threshold": args.sky_threshold,
        },
        "depth_png": None if args.no_png else {
            "resolution": [out_w, out_h] if args.png_scale == "video" else [render_w, render_h],
            "scale": args.png_scale,
            "encoding": "0 = no data; 1..65535 = encode_min + (code - 1) * scale_m",
            "encode_min_m": args.encode_min,
            "encode_max_m": args.encode_max,
            "scale_m": (args.encode_max - args.encode_min) / 65534.0,
        },
        "views": summary,
        "elapsed_s": round(time.time() - started_all, 1),
        "notes": [
            "Depth is rendered with Open3D ray casting (mesh) or a z-buffer (point cloud), not from Cesium.",
            "The default geometry is the dense Individualised mesh that backs the labelled point cloud.",
            "Point-cloud mode remains available with --source pointcloud.",
            "Gaps are inpainted, and large below-horizon gaps use a locally fitted road plane.",
            "Sky (black pixels connected to the top of the video) is left without depth (PNG code 0).",
        ],
    }
    report_name = (
        "depth_report.render_only.json"
        if args.no_video and args.no_png
        else "depth_report.json"
    )
    (depth_dir / report_name).write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("\n=== summary ===")
    print(json.dumps({
        "tile": tile.name,
        "source": geometry_source,
        "points_used": int(len(selected)),
        "mesh_triangles": int(len(mesh.triangles)) if use_mesh else 0,
        "views": {key: value["frames"] for key, value in summary.items()},
        "elapsed_s": round(time.time() - started_all, 1),
        "output": str(depth_dir),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
