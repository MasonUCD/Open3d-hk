"""Rasterise the labelled point cloud into aligned depth, semantic and instance maps.

Every map is produced from the same top-down z-buffer, so a pixel in the depth,
semantic and instance products always refers to the same surface point.  The
top-down depth map is a digital surface model (DSM): each pixel stores the HKPD
elevation of the highest point above that pixel.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .classes import SEMANTIC_COLORS, SEMANTIC_NAMES
from .output import instance_palette

_PLY_TYPES: Dict[str, str] = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


@dataclass
class Cloud:
    xyz: np.ndarray
    origin: np.ndarray
    semantic: np.ndarray
    instance: np.ndarray


@dataclass
class Grid:
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    pixel: float
    width: int
    height: int


def _read_ply_header(stream) -> Tuple[int, np.dtype]:
    lines: List[str] = []
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("unexpected end of PLY header")
        text = line.decode("ascii", "replace").strip()
        lines.append(text)
        if text == "end_header":
            break
    if not lines or lines[0] != "ply":
        raise ValueError("not a PLY file")
    count = None
    names: List[str] = []
    formats: List[str] = []
    offsets: List[int] = []
    offset = 0
    in_vertex = False
    for text in lines:
        parts = text.split()
        if len(parts) >= 3 and parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
        elif len(parts) >= 3 and parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError("list properties on vertex elements are not supported")
            typ, name = parts[1], parts[2]
            if typ not in _PLY_TYPES:
                raise ValueError(f"unsupported PLY property type: {typ}")
            fmt = _PLY_TYPES[typ]
            names.append(name)
            formats.append(fmt)
            offsets.append(offset)
            offset += np.dtype(fmt).itemsize
    if count is None:
        raise ValueError("PLY header has no vertex element")
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": offset})
    return count, dtype


def load_points(path: str, chunk: int = 2_000_000) -> Cloud:
    """Read x/y/z and the two label fields from a points.ply file."""
    required = ["x", "y", "z", "semantic_id", "instance_id"]
    with open(path, "rb") as stream:
        count, dtype = _read_ply_header(stream)
        missing = [name for name in required if name not in dtype.names]
        if missing:
            raise ValueError(f"{path} is missing PLY fields: {', '.join(missing)}")
        xyz_parts: List[np.ndarray] = []
        semantic_parts: List[np.ndarray] = []
        instance_parts: List[np.ndarray] = []
        done = 0
        while done < count:
            n = min(chunk, count - done)
            record = np.fromfile(stream, dtype=dtype, count=n)
            if len(record) == 0:
                raise ValueError("truncated PLY vertex data")
            done += len(record)
            xyz_parts.append(
                np.column_stack([record["x"], record["y"], record["z"]]).astype(np.float64)
            )
            semantic_parts.append(record["semantic_id"].astype(np.uint8))
            instance_parts.append(record["instance_id"].astype(np.uint32))
    xyz64 = np.concatenate(xyz_parts, axis=0)
    origin = xyz64.min(axis=0)
    xyz = (xyz64 - origin).astype(np.float32)
    return Cloud(
        xyz=xyz,
        origin=origin,
        semantic=np.concatenate(semantic_parts, axis=0),
        instance=np.concatenate(instance_parts, axis=0),
    )


def make_grid(origin: np.ndarray, xyz: np.ndarray, pixel: float,
              crop: Optional[Sequence[float]] = None) -> Grid:
    if pixel <= 0:
        raise ValueError("pixel size must be positive")
    mn = origin[:2]
    mx = origin[:2] + xyz[:, :2].max(axis=0).astype(np.float64)
    if crop is not None:
        cx0, cy0, cx1, cy1 = [float(v) for v in crop]
        mn = np.maximum(mn, [cx0, cy0])
        mx = np.minimum(mx, [cx1, cy1])
        if (mx <= mn).any():
            raise ValueError("crop does not intersect the point cloud")
    width = int(np.ceil((mx[0] - mn[0]) / pixel))
    height = int(np.ceil((mx[1] - mn[1]) / pixel))
    return Grid(
        min_x=float(mn[0]), min_y=float(mn[1]),
        max_x=float(mx[0]), max_y=float(mx[1]),
        pixel=float(pixel), width=max(width, 1), height=max(height, 1),
    )


def _flat_indices(grid: Grid, x: np.ndarray, y: np.ndarray, origin: np.ndarray) -> np.ndarray:
    x_min = np.float32(grid.min_x - origin[0])
    y_max = np.float32(grid.max_y - origin[1])
    pixel = np.float32(grid.pixel)
    col = np.floor((x - x_min) / pixel)
    row = np.floor((y_max - y) / pixel)
    np.clip(col, 0, grid.width - 1, out=col)
    np.clip(row, 0, grid.height - 1, out=row)
    return row.astype(np.int64) * grid.width + col.astype(np.int64)


def _fill_holes(winners: np.ndarray, grid: Grid, fill_px: float) -> Tuple[np.ndarray, float]:
    missing = winners < 0
    fraction = float(missing.mean()) if missing.size else 0.0
    if not missing.any():
        return winners, fraction
    if missing.all():
        return winners, fraction
    src = winners.reshape(grid.height, grid.width)
    missing2 = missing.reshape(grid.height, grid.width)
    dist, (ri, ci) = ndimage.distance_transform_edt(missing2, return_indices=True)
    within = missing2 & (dist <= float(fill_px))
    src[within] = src[ri[within], ci[within]]
    return src.ravel(), fraction


def rasterise(cloud: Cloud, grid: Grid, fill_px: float = 2.0) -> Dict[str, np.ndarray]:
    """Z-buffer the cloud from above; the highest point owns each pixel."""
    z = cloud.xyz[:, 2]
    flat = _flat_indices(grid, cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.origin)
    order = np.lexsort((z, flat))
    flat_sorted = flat[order]
    last = np.empty(len(flat_sorted), dtype=bool)
    last[-1] = True
    if len(flat_sorted) > 1:
        last[:-1] = flat_sorted[1:] != flat_sorted[:-1]
    winners = np.full(grid.width * grid.height, -1, dtype=np.int64)
    winners[flat_sorted[last]] = order[last]
    winners, hole_fraction = _fill_holes(winners, grid, fill_px)

    valid = winners >= 0
    win = winners[valid]
    size = (grid.height, grid.width)

    depth = np.full(grid.width * grid.height, np.nan, dtype=np.float32)
    depth[valid] = z[win] + np.float32(cloud.origin[2])

    semantic = np.full(grid.width * grid.height, 255, dtype=np.uint8)
    semantic[valid] = cloud.semantic[win]

    instance = np.zeros(grid.width * grid.height, dtype=np.uint32)
    instance[valid] = cloud.instance[win]

    return {
        "depth": depth.reshape(size),
        "semantic": semantic.reshape(size),
        "instance": instance.reshape(size),
        "valid": valid.reshape(size),
        "hole_fraction": np.float64(hole_fraction),
    }


def shade_white_model(depth: np.ndarray, pixel: float, background: int = 252,
                      smooth: float = 5.0) -> np.ndarray:
    """Shade the DSM into an untextured white-model preview."""
    valid = np.isfinite(depth)
    if not valid.any():
        return np.full(depth.shape, background, dtype=np.uint8)
    filled = depth
    if not valid.all():
        ri, ci = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled = depth[ri, ci]
    if smooth >= 3:
        filled = ndimage.median_filter(filled, size=int(smooth), mode="nearest")
    if smooth > 0:
        sigma = 0.6 if smooth >= 3 else smooth
        filled = ndimage.gaussian_filter(filled, sigma=sigma, mode="nearest")
    gy, gx = np.gradient(filled.astype(np.float64), float(pixel))
    nx = np.clip(-gx, -4.0, 4.0)
    ny = np.clip(gy, -4.0, 4.0)
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    light = np.array([-0.45, 0.55, 0.70], dtype=np.float64)
    light /= np.linalg.norm(light)
    diffuse = np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / norm, 0.0, 1.0)
    shade = 0.50 + 0.50 * diffuse
    image = np.clip(235.0 * shade, 0, 255).astype(np.uint8)
    image[~valid] = background
    return image


def depth_preview(depth: np.ndarray, background: int = 0) -> np.ndarray:
    valid = np.isfinite(depth)
    image = np.full(depth.shape, background, dtype=np.uint8)
    if not valid.any():
        return image
    lo, hi = np.percentile(depth[valid], [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((depth[valid] - lo) / (hi - lo), 0.0, 1.0)
    image[valid] = np.clip(255.0 - 215.0 * t, 0, 255).astype(np.uint8)
    return image


def encode_depth_png(depth: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Encode elevation into 16 bits; 0 is nodata, 1..65535 are valid."""
    valid = np.isfinite(depth)
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    if not valid.any():
        return encoded, 0.0, 0.0, 1.0
    zmin = float(depth[valid].min())
    zmax = float(depth[valid].max())
    span = zmax - zmin
    scale = span / 65534.0 if span > 0 else 1.0
    codes = np.clip(np.rint((depth[valid] - zmin) / scale), 0, 65534).astype(np.uint16)
    encoded[valid] = codes + 1
    return encoded, zmin, zmax, scale


def semantic_rgb(semantic: np.ndarray, background: Sequence[int] = (245, 245, 245)) -> np.ndarray:
    clipped = np.clip(semantic.astype(np.int16), 0, len(SEMANTIC_COLORS) - 1)
    image = SEMANTIC_COLORS[clipped].copy()
    image[semantic >= len(SEMANTIC_COLORS)] = background
    return image


def instance_rgb(instance: np.ndarray, palette: np.ndarray,
                 background: Sequence[int] = (245, 245, 245)) -> np.ndarray:
    clipped = np.clip(instance, 0, len(palette) - 1)
    image = palette[clipped].copy()
    image[instance == 0] = background
    return image


def _world_file(png_path: str, grid: Grid) -> None:
    path = os.path.splitext(png_path)[0] + ".pgw"
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"{grid.pixel:.10f}\n")
        f.write("0.0\n")
        f.write("0.0\n")
        f.write(f"{-grid.pixel:.10f}\n")
        f.write(f"{grid.min_x + grid.pixel / 2.0:.10f}\n")
        f.write(f"{grid.max_y - grid.pixel / 2.0:.10f}\n")


def _save_png(path: str, array: np.ndarray, grid: Grid) -> None:
    Image.fromarray(array).save(path)
    _world_file(path, grid)


def write_semantic_legend(path: str) -> None:
    row = 34
    img = Image.new("RGB", (460, row * len(SEMANTIC_NAMES) + 20), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for i, name in enumerate(SEMANTIC_NAMES):
        y = 10 + i * row
        color = tuple(int(v) for v in SEMANTIC_COLORS[i])
        draw.rectangle([12, y + 4, 42, y + 28], fill=color, outline=(30, 30, 30))
        draw.text((54, y + 6), f"{i}: {name}", fill=(20, 20, 20), font=font)
    img.save(path)


def _class_counts(semantic: np.ndarray) -> Dict[str, int]:
    counts = np.bincount(semantic.ravel(), minlength=len(SEMANTIC_NAMES) + 1)
    result = {SEMANTIC_NAMES[i]: int(counts[i]) for i in range(len(SEMANTIC_NAMES))}
    result["nodata"] = int(counts[255]) if counts.size > 255 else 0
    return result


def render_points_maps(
    points_path: str,
    out_dir: str,
    pixel: float = 0.5,
    fill_px: float = 2.0,
    crop: Optional[Sequence[float]] = None,
    max_pixels: int = 60_000_000,
    sheet: Optional[str] = None,
) -> Dict[str, object]:
    """Render and write depth, white-model, semantic and instance maps."""
    os.makedirs(out_dir, exist_ok=True)
    cloud = load_points(points_path)
    grid = make_grid(cloud.origin, cloud.xyz, pixel, crop)
    if grid.width * grid.height > max_pixels:
        raise ValueError(
            f"grid would be {grid.width} x {grid.height} pixels; increase --pixel or --max-pixels"
        )

    layers = rasterise(cloud, grid, fill_px=fill_px)
    depth = layers["depth"]
    semantic = layers["semantic"]
    instance = layers["instance"]
    valid = layers["valid"]
    instance_count = int(cloud.instance.max())

    palette = instance_palette(instance_count)

    depth_path = os.path.join(out_dir, "depth.npy")
    np.save(depth_path, depth)
    encoded, zmin, zmax, scale = encode_depth_png(depth)
    _save_png(os.path.join(out_dir, "depth.png"), encoded, grid)
    _save_png(os.path.join(out_dir, "depth_vis.png"), depth_preview(depth), grid)
    _save_png(os.path.join(out_dir, "white_model.png"), shade_white_model(depth, grid.pixel), grid)

    np.save(os.path.join(out_dir, "semantic_ids.npy"), semantic)
    _save_png(os.path.join(out_dir, "semantic.png"), semantic_rgb(semantic), grid)
    _save_png(os.path.join(out_dir, "semantic_ids.png"), semantic, grid)
    write_semantic_legend(os.path.join(out_dir, "semantic_legend.png"))

    np.save(os.path.join(out_dir, "instance_ids.npy"), instance)
    _save_png(os.path.join(out_dir, "instance.png"), instance_rgb(instance, palette), grid)
    instance_ids_png = np.clip(instance, 0, 65534).astype(np.uint16)
    _save_png(os.path.join(out_dir, "instance_ids.png"), instance_ids_png, grid)

    rendered_instances = int(np.unique(instance[instance > 0]).size)
    counts = _class_counts(semantic)
    total = int(valid.sum())
    class_pixels = {
        name: {
            "pixels": int(counts[name]),
            "fraction": float(counts[name] / total) if total else 0.0,
        }
        for name in SEMANTIC_NAMES
    }
    depth_values = depth[valid]
    decoded = zmin + (encoded.astype(np.float64) - 1.0) * scale
    decode_error = np.abs(decoded[valid] - depth_values)
    present_classes = sorted(int(v) for v in np.unique(semantic[valid]) if v < len(SEMANTIC_NAMES))
    alignment_ok = bool(
        np.array_equal(semantic == 255, ~valid)
        and np.array_equal(instance == 0, ~valid)
        and np.isfinite(depth).sum() == valid.sum()
    )
    report = {
        "point_count": int(len(cloud.xyz)),
        "grid_pixels": int(grid.width * grid.height),
        "valid_pixels": total,
        "coverage_before_fill": float(1.0 - layers["hole_fraction"]),
        "coverage_after_fill": float(total / (grid.width * grid.height)),
        "fill_radius_px": float(fill_px),
        "depth_min_m": float(zmin),
        "depth_max_m": float(zmax),
        "depth_mean_m": float(depth_values.mean()) if total else None,
        "depth_png_max_error_mm": float(decode_error.max() * 1000.0) if total else None,
        "class_pixels": class_pixels,
        "semantic_classes_present": present_classes,
        "instance_count": instance_count,
        "instances_rendered": rendered_instances,
        "instance_pixels": int((instance > 0).sum()),
        "instance_ids_fit_16bit": bool(instance_count < 65535),
        "alignment_ok": alignment_ok,
    }

    used_colors = {}
    present = np.unique(instance)
    for i in present:
        i = int(i)
        if i > 0 and i < len(palette):
            used_colors[str(i)] = [int(v) for v in palette[i]]

    meta = {
        "dataset": "Hong Kong 3D Visualisation Map",
        "product": "Tile-based models",
        "sheet": sheet or os.path.basename(os.path.dirname(os.path.normpath(points_path))).replace("_pointcloud", ""),
        "crs": "EPSG:2326 (HK1980 grid, HKPD height)",
        "view": "orthographic top-down (camera above, +z towards camera)",
        "pixel_size_m": float(grid.pixel),
        "width": int(grid.width),
        "height": int(grid.height),
        "bounds": [grid.min_x, grid.min_y, grid.max_x, grid.max_y],
        "point_count": int(len(cloud.xyz)),
        "files": {
            "depth_npy": "depth.npy",
            "depth_png": "depth.png",
            "depth_preview": "depth_vis.png",
            "white_model": "white_model.png",
            "semantic_npy": "semantic_ids.npy",
            "semantic_rgb": "semantic.png",
            "semantic_ids": "semantic_ids.png",
            "semantic_legend": "semantic_legend.png",
            "instance_npy": "instance_ids.npy",
            "instance_rgb": "instance.png",
            "instance_ids": "instance_ids.png",
        },
        "depth": {
            "npy_dtype": "float32",
            "npy_units": "m above HKPD",
            "npy_nodata": None,
            "surface": "highest point in each pixel (DSM)",
            "png_dtype": "uint16",
            "png_encoding": "0 = nodata, 1..65535 = depth_min_m + (code - 1) * scale_m",
            "depth_min_m": float(zmin),
            "scale_m": float(scale),
            "depth_max_m": float(zmax),
        },
        "semantic": {
            "npy_dtype": "uint8",
            "nodata": 255,
            "classes": [
                {"id": i, "name": name, "color": [int(v) for v in SEMANTIC_COLORS[i]]}
                for i, name in enumerate(SEMANTIC_NAMES)
            ],
        },
        "instance": {
            "npy_dtype": "uint32",
            "nodata": 0,
            "instance_count": instance_count,
            "palette": used_colors,
        },
        "fill_radius_px": float(fill_px),
        "notes": [
            "All three maps share one z-buffer, so they are pixel-aligned.",
            "Each pixel stores the highest point; walls, overhangs and ground under buildings are not visible.",
            "Small holes left by sparse sampling are filled from the nearest rendered pixel within fill_radius_px.",
        ],
    }
    with open(os.path.join(out_dir, "maps.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "maps_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    return {"meta": meta, "report": report}
